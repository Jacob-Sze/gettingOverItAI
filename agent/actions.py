"""Macro-actions and the backend that drives the real game.

A macro-action puts the hammer target at an offset from the pot and holds it for hold_time_s.
EnvConfig.action_targets() lists the offsets.

Default ("offset" mode, from dLearn.py): one relative mouse delta per action, then the mouse is left
alone. "closed_loop" mode instead steers the target every frame using the position the mod
reports (targetDx/Dy), and falls back to open-loop tracking if that is NaN.

Calibration for closed_loop (game open, standing on flat ground):
    python -m agent.actions --calibrate --io-dir "<game folder>/agent_io"
prints mouse counts per world unit and the largest hammer reach seen; put them in
EnvConfig.pixels_per_unit and hammer_reach.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from typing import Optional, Protocol

from .config import EnvConfig
from .protocol import CommandWriter, Frame, StateFileReader


# The mod's paused field. Any nonzero value means: send no input and wait.
PAUSE_REASONS = {1: "F8", 2: "game window not focused", 3: "game menu open (Escape)"}


class CommandRejected(RuntimeError):
    """The mod ran a command and reported lastCmdOk = 0."""


class Backend(Protocol):
    """What GOIEnv needs from a game. GameBackend and MockBackend implement it."""

    def reset(self, spec) -> Frame: ...  # spec: env.ResetSpec

    def step_frame(self, target_dx: float, target_dy: float) -> Frame: ...  # closed_loop: steer, next frame

    def mouse_move(self, dx: int, dy: int) -> None: ...  # offset: one relative mouse delta

    def wait_frame(self) -> Frame: ...  # next frame, no input

    def close(self) -> None: ...


class Win32Mouse:
    """Relative mouse movement through user32.mouse_event (no pywin32 needed)."""

    MOUSEEVENTF_MOVE = 0x0001

    def __init__(self):
        if sys.platform != "win32":
            raise RuntimeError("The real-game backend needs Windows. Use --env mock elsewhere.")
        import ctypes

        self._user32 = ctypes.windll.user32
        try:  # make Unity pixels match Windows pixels 1:1
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            self._user32.SetProcessDPIAware()

    def game_is_foreground(self) -> bool:
        hwnd = self._user32.GetForegroundWindow()
        buf = __import__("ctypes").create_unicode_buffer(256)
        self._user32.GetWindowTextW(hwnd, buf, 256)
        return "Getting Over It" in buf.value

    def cursor_pos(self):
        import ctypes
        from ctypes import wintypes

        pt = wintypes.POINT()
        self._user32.GetCursorPos(ctypes.byref(pt))
        return pt.x, pt.y

    def window_rect(self):
        """Client area of the foreground (game) window in screen pixels: (left, top, right, bottom)."""
        import ctypes
        from ctypes import wintypes

        hwnd = self._user32.GetForegroundWindow()
        rc = wintypes.RECT()
        self._user32.GetClientRect(hwnd, ctypes.byref(rc))
        tl = wintypes.POINT(0, 0)
        self._user32.ClientToScreen(hwnd, ctypes.byref(tl))
        return tl.x, tl.y, tl.x + rc.right, tl.y + rc.bottom

    def set_cursor_pos(self, x: int, y: int) -> None:
        if self.game_is_foreground():
            self._user32.SetCursorPos(int(x), int(y))

    def move(self, dx: int, dy: int) -> None:
        # Second guard besides the mod's pause flag: never move the cursor over another window.
        if (dx or dy) and self.game_is_foreground():
            self._user32.mouse_event(self.MOUSEEVENTF_MOVE, int(dx), int(dy), 0, 0)


class CursorGuard:
    """Keeps the OS cursor away from the screen edge, where it would stop and swallow mouse moves.

    mode "off": only counts how close to an edge the cursor was. "episode": recenters once per
    episode (call on_reset during the settle, when the pot is at rest). "edge": also recenters before a
    move whose delta would take the cursor within `margin` px of the window edge.
    A recenter is a cursor jump: if the game follows the cursor position (not raw device deltas) it
    shows up as one stray hammer motion, so it is counted and printed, and "episode" does it only at
    resets. Needs a mouse with cursor_pos/window_rect/set_cursor_pos (Win32Mouse); others are ignored.
    """

    def __init__(self, mouse, mode: str = "episode", margin: int = 300):
        self.mouse, self.mode, self.margin = mouse, mode, margin
        self.moves = self.near_edge = self.recenters = 0
        self.available = all(hasattr(mouse, n) for n in ("cursor_pos", "window_rect", "set_cursor_pos"))

    def _room(self):
        """Pixels from the cursor to each window edge: (left, up, right, down)."""
        x, y = self.mouse.cursor_pos()
        l, t, r, b = self.mouse.window_rect()
        return x - l, y - t, r - x, b - y

    def recenter(self) -> None:
        l, t, r, b = self.mouse.window_rect()
        self.mouse.set_cursor_pos((l + r) // 2, (t + b) // 2)
        self.recenters += 1

    def on_reset(self) -> None:
        if self.available and self.mode in ("episode", "edge"):
            self.recenter()

    def before_move(self, dx: int, dy: int) -> None:
        if not self.available:
            return
        left, up, right, down = self._room()
        self.moves += 1
        if min(left, up, right, down) < self.margin:
            self.near_edge += 1
        if self.mode != "edge":
            return
        # screen y grows downward, mouse dy > 0 moves the cursor down
        after = (left + dx, up + dy, right - dx, down - dy)
        if min(after) < self.margin and min(after) < min(left, up, right, down):
            self.recenter()

    def summary(self) -> str:
        pct = 100.0 * self.near_edge / self.moves if self.moves else 0.0
        return f"cursor near a screen edge before {self.near_edge}/{self.moves} moves ({pct:.0f}%), recentered {self.recenters}x"


class OffsetTracker:
    """dLearn.py's offset tracking: the hammer's mouse offset is assumed to be the last commanded
    target, and each action sends (new target - that offset) as one relative mouse delta.

    The game caps how far the hammer target can go, so after an 800-count action the real offset
    is smaller than the tracked one and later deltas start from the wrong place. With resync=True
    the tracked offset is replaced at the start of each action by the reported hammer target
    (targetDx/Dy, world units) times a counts-per-unit ratio estimated from uncapped deltas.
    """

    def __init__(self, resync: bool = False, min_samples: int = 5):
        self.resync = resync
        self.min_samples = min_samples
        self.offset = (0.0, 0.0)
        self.ratios: list = []
        self.max_target = 0.0

    def reset(self) -> None:
        self.offset = (0.0, 0.0)  # assume centered at the start

    @property
    def counts_per_unit(self) -> Optional[float]:
        if len(self.ratios) < self.min_samples:
            return None
        r = sorted(self.ratios)
        return r[len(r) // 2]

    def delta_for(self, target, fr: Optional[Frame]) -> tuple[int, int]:
        cpu = self.counts_per_unit
        if self.resync and cpu is not None and fr is not None and not math.isnan(fr.target_dx):
            self.offset = (fr.target_dx * cpu, -fr.target_dy * cpu)
        dx = int(round(target[0] - self.offset[0]))
        dy = int(round(target[1] - self.offset[1]))
        self.offset = (self.offset[0] + dx, self.offset[1] + dy)
        return dx, dy

    def learn(self, delta, before: Frame, after: Frame) -> None:
        """Record counts per world unit from a delta whose start and end were both clearly
        inside the cap (otherwise the cursor stopped early and the ratio is meaningless)."""
        if math.isnan(before.target_dx) or math.isnan(after.target_dx):
            return
        nb, na = math.hypot(before.target_dx, before.target_dy), math.hypot(after.target_dx, after.target_dy)
        self.max_target = max(self.max_target, nb, na)
        moved = math.hypot(after.target_dx - before.target_dx, after.target_dy - before.target_dy)
        counts = math.hypot(*delta)
        if counts >= 20 and moved > 1e-3 and max(nb, na) < 0.85 * self.max_target:
            self.ratios = (self.ratios + [counts / moved])[-50:]


def mouse_delta(err_x: float, err_y: float, cfg: EnvConfig) -> tuple[int, int]:
    """World-unit target error -> clipped mouse counts. Screen y points down."""
    k = cfg.pixels_per_unit * cfg.mouse_gain
    mx = max(-cfg.max_mouse_step, min(cfg.max_mouse_step, round(err_x * k)))
    my = max(-cfg.max_mouse_step, min(cfg.max_mouse_step, round(-err_y * k)))
    return int(mx), int(my)


class GameBackend:
    def __init__(self, cfg: EnvConfig, mouse=None):
        self.cfg = cfg
        os.makedirs(cfg.io_dir, exist_ok=True)
        self.reader = StateFileReader(os.path.join(cfg.io_dir, "state.txt"))
        self.commands = CommandWriter(os.path.join(cfg.io_dir, "command.txt"))
        self.mouse = mouse if mouse is not None else Win32Mouse()
        self.cursor = CursorGuard(self.mouse, cfg.recenter_cursor, cfg.edge_margin_px)
        self.last: Optional[Frame] = None
        self._open_loop_offset = (0.0, 0.0)  # fallback only
        self._slot_saved = False
        self._deaths_handled = 0
        self._slot_missing = set()  # section slots the mod doesn't have: use resetat instead
        self._was_paused = 0
        if cfg.time_scale is not None:
            self._command("timescale", str(cfg.time_scale))

    def _command(self, cmd: str, *args, timeout: float = 3.0, check: bool = True) -> Frame:
        seq = self.commands.send(cmd, *args)
        deadline = time.monotonic() + timeout
        while True:
            fr = self._next()
            if fr.paused:
                deadline = time.monotonic() + timeout  # the mod may be frozen; don't time out while paused
            if fr.cmd_ack >= seq:
                if check and fr.cmd_ack == seq and not fr.cmd_ok:
                    raise CommandRejected(f"Mod rejected '{cmd},{','.join(map(str, args))}' (see the BepInEx log).")
                return fr
            if time.monotonic() > deadline:
                raise TimeoutError(f"Mod did not acknowledge '{cmd}'. Is this the updated mod.cs?")

    def save_slot(self, slot: Optional[str] = None) -> None:
        self._command("save", slot or self.cfg.reset_slot)
        self._slot_saved = True

    def reset(self, spec) -> Frame:
        """Teleport to the episode start.

        Section with a saved slot (save-start): reset,<slot>,dx,dy restores that exact pose.
        Section without one: resetat,x,y,dx,dy puts the pot at the section's start_pos in the
        mod's template pose (upright), nudged up until clear of terrain.
        No section: the spot the player was standing on when training started.
        """
        self._wait_for_game_respawn()
        dx, dy = (f"{v:.4f}" for v in spec.pot_offset)
        if spec.start_pos is None:
            if not self._slot_saved:
                self.save_slot(spec.slot)
            self.last = self._command("reset", spec.slot, dx, dy)
        else:
            fr = None
            if spec.slot and spec.slot not in self._slot_missing:
                fr = self._command("reset", spec.slot, dx, dy, check=False)
                if not fr.cmd_ok:
                    self._slot_missing.add(spec.slot)
                    print(f"[agent] no saved start '{spec.slot}', using resetat {spec.start_pos} from sections.json",
                          flush=True)
            if fr is None or not fr.cmd_ok:
                x, y = spec.start_pos
                try:
                    fr = self._command("resetat", f"{x:.4f}", f"{y:.4f}", dx, dy)
                except CommandRejected as e:
                    raise CommandRejected(
                        f"{e} The mod couldn't place the pot clear of terrain near ({x}, {y}). Check start_pos in "
                        f"sections.json, or save the exact start with: python -m agent.sections save-start --name "
                        f"{spec.slot}") from None
            self.last = fr
        self._open_loop_offset = (0.0, 0.0)
        self.cursor.on_reset()  # cursor back at the window center before the hammer settles
        # Settle: the pot comes to rest (after resetat it may drop a little onto the ground). In
        # closed_loop mode the hammer also moves to its jittered start target; in offset mode the
        # mouse is left alone, as dLearn.py did.
        t0 = self.last.time
        while True:
            if self.cfg.action_mode == "closed_loop":
                self.step_frame(*spec.hammer_target)
            else:
                self.wait_frame()
            waited = self.last.time - t0
            speed = math.hypot(self.last.pot_vx, self.last.pot_vy)
            if waited >= self.cfg.settle_time_s and (speed <= self.cfg.rest_speed or waited >= self.cfg.settle_max_s):
                return self.last

    def _wait_for_game_respawn(self) -> None:
        """After a real death the game resets the player itself ~1 s later. Teleporting before that
        would be undone by the game's reset, so wait for it to finish, then a little longer."""
        fr = self._next()
        if not fr.dying and fr.deaths == self._deaths_handled:
            return
        print("[agent] died, waiting for the game's own reset", flush=True)
        while fr.dying:
            fr = self._next()
        t0 = fr.time
        while fr.time - t0 < self.cfg.death_settle_s:
            fr = self._next()
        self._deaths_handled = fr.deaths
        self.last = fr

    def _paused(self) -> bool:
        if self.last is not None and self.last.paused:
            return True
        fg = getattr(self.mouse, "game_is_foreground", None)
        return fg is not None and not fg()

    def _next(self) -> Frame:
        """Next frame. While paused (F8, window not focused, game menu open) wait as long as it takes."""
        while True:
            try:
                fr = self.reader.wait_next(self.cfg.frame_timeout_s)
            except TimeoutError:
                if self._paused():
                    continue  # Unity can stop updating entirely when it isn't focused
                raise
            paused = int(fr.paused)
            if paused != self._was_paused:
                why = PAUSE_REASONS.get(paused, f"paused={paused}")
                print(f"[agent] paused ({why}), sending no input" if paused else "[agent] resumed", flush=True)
                self._was_paused = paused
            return fr

    def mouse_move(self, dx: int, dy: int) -> None:
        """One relative mouse delta (offset mode). Waits out a pause first, so the delta is never lost."""
        while self._paused():
            self.last = self._next()
        self.cursor.before_move(dx, dy)
        self.mouse.move(dx, dy)

    def wait_frame(self) -> Frame:
        self.last = self._next()
        return self.last

    def step_frame(self, target_dx: float, target_dy: float) -> Frame:
        fr = self.last
        if fr is not None and fr.paused:
            pass  # paused: no mouse input; game time is frozen, so the macro-action just waits
        elif fr is not None and not math.isnan(fr.target_dx):
            self.mouse.move(*mouse_delta(target_dx - fr.target_dx, target_dy - fr.target_dy, self.cfg))
        else:
            ox, oy = self._open_loop_offset
            k = self.cfg.pixels_per_unit
            self.mouse.move(round((target_dx - ox) * k), round(-(target_dy - oy) * k))
            self._open_loop_offset = (target_dx, target_dy)
        self.last = self._next()
        return self.last

    def close(self) -> None:
        pass


def calibrate(cfg: EnvConfig, counts: int = 40, trials: int = 8) -> None:
    """Send known mouse deltas and measure how far the game's hammer cursor moves."""
    reader = StateFileReader(os.path.join(cfg.io_dir, "state.txt"))
    mouse = Win32Mouse()
    ratios, reach = [], 0.0
    for i in range(trials):
        sign = 1 if i % 2 == 0 else -1
        before = reader.wait_next(cfg.frame_timeout_s)
        mouse.move(sign * counts, 0)
        for _ in range(10):
            after = reader.wait_next(cfg.frame_timeout_s)
            reach = max(reach, math.hypot(after.hammer_dx, after.hammer_dy))
        moved = abs(after.target_dx - before.target_dx)
        if moved > 1e-4 and not math.isnan(moved):
            ratios.append(counts / moved)
        print(f"trial {i}: cursor moved {moved:.3f} units for {counts} counts")
    for _ in range(4):  # sweep out to full reach
        mouse.move(0, -1000)
        for _ in range(15):
            fr = reader.wait_next(cfg.frame_timeout_s)
            reach = max(reach, math.hypot(fr.hammer_dx, fr.hammer_dy))
    if ratios:
        ratios.sort()
        print(f"pixels_per_unit ~ {ratios[len(ratios) // 2]:.1f}  (median of {len(ratios)})")
    else:
        print("Cursor never moved: is targetDx NaN in state.txt? Check the BepInEx log.")
    print(f"hammer_reach   ~ {reach:.2f} world units (largest |hammer - pot| seen)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--io-dir", default=None)
    ap.add_argument("--calibrate", action="store_true")
    a = ap.parse_args()
    c = EnvConfig()
    if a.io_dir:
        c.io_dir = a.io_dir
    if a.calibrate:
        calibrate(c)
    else:
        unit = "mouse counts, screen y down" if c.action_mode == "offset" else "world units from the pot"
        print(f"{c.num_actions} actions, mode {c.action_mode} ({unit})")
        for i, (dx, dy) in enumerate(c.action_targets()):
            print(f"action {i:2d}: target ({dx:+.2f}, {dy:+.2f})")
