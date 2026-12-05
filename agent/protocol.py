"""The file protocol between the BepInEx mod (mod.cs) and Python.

state.txt (mod -> Python), rewritten every Unity frame, one line ending in a newline:

    v5,frame,time,potX,potY,potVx,potVy,hammerAngle,hammerAngVel,hammerDx,hammerDy,
    targetDx,targetDy,hammerContact,potContact,lastCmdSeq,lastCmdOk,paused,deaths,dying

paused: 0 running, 1 paused with F8, 2 game window not focused, 3 game menu open (Escape).
While paused Time.timeScale is 0, so the episode is frozen and Python must not send mouse input.
deaths: real deaths since the game started (the water at the start, via the game's
RestartOnContact script). dying: 1 while the game's own death reset (~1 s) is pending.

World units. hammer*/target* are relative to the pot. Missing values are NaN (floats)
or -1 (flags).

command.txt (Python -> mod), one line: "<seq>,<command>[,<args>...]". The mod runs a
command once, when seq goes up, and echoes the seq back as lastCmdSeq, with lastCmdOk = 1
if it worked (0, for example, when a reset names a slot that doesn't exist).
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, fields
from typing import Optional

STATE_VERSION = "v5"
STATE_FIELDS = 20  # including the version tag


@dataclass(frozen=True)
class Frame:
    frame: int
    time: float
    pot_x: float
    pot_y: float
    pot_vx: float
    pot_vy: float
    hammer_angle: float  # degrees in [0, 360)
    hammer_w: float      # hammer angular velocity, degrees/s (Unity's unit)
    hammer_dx: float
    hammer_dy: float
    target_dx: float
    target_dy: float
    hammer_contact: int  # 1 touching terrain, 0 not, -1 unknown
    pot_contact: int
    cmd_ack: int
    cmd_ok: int = 1
    paused: int = 0
    deaths: int = 0
    dying: int = 0

    def as_list(self) -> list:
        return [getattr(self, f.name) for f in fields(self)]

    @staticmethod
    def field_names() -> list:
        return [f.name for f in fields(Frame)]


def parse_state_line(text: str) -> Optional[Frame]:
    """Return a Frame, or None if the text is empty, partial, or the wrong version.

    The mod rewrites the file every frame, so a read can catch it half-written.
    We only accept a line that ends in a newline and has every field.
    """
    if not text or not text.endswith("\n"):
        return None
    parts = text.strip().split(",")
    if len(parts) != STATE_FIELDS or parts[0] != STATE_VERSION:
        return None
    try:
        frame = int(parts[1])
        floats = [float(p) for p in parts[2:13]]
        flags = [int(p) for p in parts[13:20]]
    except ValueError:
        return None
    # time, pot state, and hammer angle/angular velocity must be real numbers;
    # hammer/target offsets may be NaN if the mod could not find them.
    if any(math.isnan(v) or math.isinf(v) for v in floats[:7]):
        return None
    return Frame(frame, *floats, *flags)


class StateFileReader:
    """Polls state.txt and returns each new frame once."""

    def __init__(self, path: str, poll_interval: float = 0.001):
        self.path = path
        self.poll_interval = poll_interval
        self.last_frame: Optional[int] = None

    def read_latest(self) -> Optional[Frame]:
        try:
            with open(self.path, "r", newline="") as f:
                text = f.read()
        except (FileNotFoundError, PermissionError, OSError):
            return None
        return parse_state_line(text)

    def wait_next(self, timeout: float = 2.0) -> Frame:
        """Block until a frame newer than the last one returned arrives."""
        deadline = time.monotonic() + timeout
        while True:
            fr = self.read_latest()
            if fr is not None and (self.last_frame is None or fr.frame > self.last_frame):
                self.last_frame = fr.frame
                return fr
            if fr is not None and self.last_frame is not None and fr.frame < self.last_frame:
                # Game restarted (frame counter reset). Accept it.
                self.last_frame = fr.frame
                return fr
            if time.monotonic() > deadline:
                raise TimeoutError(
                    f"No new frame in {self.path} for {timeout}s. Is the game running with the mod, "
                    f"and does --io-dir match the mod's AgentIO.Directory setting?"
                )
            time.sleep(self.poll_interval)


class CommandWriter:
    """Writes command.txt atomically (write temp file, then rename over)."""

    def __init__(self, path: str):
        self.path = path
        self.seq = int(time.time())  # start above anything a previous run used

    def send(self, command: str, *args, retries: int = 50) -> int:
        self.seq += 1
        line = ",".join([str(self.seq), command] + [str(a) for a in args]) + "\n"
        tmp = self.path + ".tmp"
        for _ in range(retries):
            try:
                with open(tmp, "w", newline="") as f:
                    f.write(line)
                os.replace(tmp, self.path)
                return self.seq
            except PermissionError:
                # The mod is reading the file right now (Windows). Try again.
                time.sleep(0.005)
        raise RuntimeError(f"Could not write {self.path}")