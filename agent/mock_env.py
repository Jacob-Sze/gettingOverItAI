"""A tiny 2D stand-in for the game, so the whole pipeline can run without Windows.

It is NOT a faithful copy of the game's physics. It only keeps the core mechanic: when
the hammer head is pressed into terrain it sticks, and moving the arm then moves the pot
(push down to rise, pull to swing over a ledge). Terrain is a staircase of ledges. It
emits the same Frame the mod writes, so GOIEnv, features, reward and DQN are exercised
end to end exactly as with the real game.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

import numpy as np

from .config import EnvConfig
from .protocol import Frame

DT = 0.02  # 50 Hz, like Unity's default fixed step
GRAVITY = 9.8
POT_RADIUS = 0.5
MOCK_COUNTS_PER_UNIT = 100.0  # offset mode: mouse counts per world unit of cursor movement (800 > cap)
HAMMER_SPEED = 5.0  # world units / s the hammer head can move relative to the pot
MAX_SPEED = 12.0

# (x where the ledge starts, height). Last entry continues forever.
DEFAULT_STEPS: Sequence[Tuple[float, float]] = ((-1e9, 0.0), (3.0, 1.2), (6.0, 2.6), (9.0, 4.0), (12.0, 5.4), (15.0, 6.8), (18.0, 8.2))
LEFT_WALL = -2.0
WATER_X = -1.2  # like the real game: water just left of the start; touching it = death
DEATH_FRAMES = 50  # the game resets the player 1 s after a death
SPAWN_X = 1.5


class MockBackend:
    def __init__(self, cfg: EnvConfig, seed: int = 0, steps: Sequence[Tuple[float, float]] = DEFAULT_STEPS,
                 start_x_range: Tuple[float, float] = (0.0, 1.5)):
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.steps = list(steps)
        self.start_x_range = start_x_range
        self.reach = cfg.hammer_reach
        self._reset_state(0.0)

    # --- terrain ---
    def ground(self, x: float) -> float:
        if x < LEFT_WALL:
            return 100.0
        h = self.steps[0][1]
        for sx, sh in self.steps:
            if x >= sx:
                h = sh
        return h

    # --- Backend API ---
    def reset(self, spec=None, start_x: Optional[float] = None) -> Frame:
        """spec: env.ResetSpec. Without one, start at start_x (or random in start_x_range)."""
        if spec is None:
            if start_x is None:
                start_x = float(self.rng.uniform(*self.start_x_range))
            self._reset_state(start_x)
            return self._frame()
        sx = spec.start_pos[0] if spec.start_pos is not None else float(self.rng.uniform(*self.start_x_range))
        dx, dy = spec.pot_offset
        self._reset_state(sx + dx, lift=max(0.0, dy))
        # settle like the real game: pot comes to rest while the hammer moves to its start target
        for _ in range(max(1, round(self.cfg.settle_time_s / DT))):
            if self.cfg.action_mode == "closed_loop":
                self._physics(np.array(spec.hammer_target, dtype=float))
            else:
                self._physics(self.target)  # offset mode: mouse left alone while settling
        return self._frame()

    def mouse_move(self, dx: int, dy: int) -> None:
        """Relative mouse delta, as in the game's trackpad mode: the cursor moves and is capped at reach."""
        t = self.target + np.array([dx, -dy], dtype=float) / MOCK_COUNTS_PER_UNIT
        r = np.linalg.norm(t)
        self.target = t * (self.reach / r) if r > self.reach else t

    def wait_frame(self) -> Frame:
        self._physics(self.target)
        return self._frame()

    def step_frame(self, target_dx: float, target_dy: float) -> Frame:
        self._physics(np.array([target_dx, target_dy], dtype=float))
        return self._frame()

    def close(self) -> None:
        pass

    # --- internals ---
    def _reset_state(self, x: float, lift: float = 0.0) -> None:
        self.p = np.array([x, self.ground(x) + POT_RADIUS + lift])
        self.v = np.zeros(2)
        self.d = np.array([0.8, -0.3])  # hammer head relative to pot
        self.target = self.d.copy()
        self.anchor: Optional[np.ndarray] = None  # planted hammer point, if any
        self.w = 0.0
        self.t = 0.0
        self.n = 0
        self.dying = 0  # frames left until the "game" resets the player after a death
        if not hasattr(self, "deaths"):
            self.deaths = 0  # like the mod: counts for the whole game session

    def _plantable(self, hw) -> bool:
        """The hammer sticks only just under a walkable surface, not in the boundary wall or deep inside a ledge."""
        g = self.ground(hw[0])
        return hw[0] >= LEFT_WALL and g - 1.0 <= hw[1] <= g

    def _on_ground(self, p) -> bool:
        return p[1] - POT_RADIUS <= self.ground(p[0]) + 1e-3

    def _resolve_pot(self, p_old, p_new):
        """Keep the pot out of the terrain. Returns (position, blocked)."""
        blocked = False
        # A riser higher than the pot's bottom blocks horizontal motion.
        if self.ground(p_new[0]) > p_new[1] - POT_RADIUS + 0.05 and self.ground(p_new[0]) > self.ground(p_old[0]):
            if self.ground(p_new[0]) > p_old[1] - POT_RADIUS + 0.05:
                p_new = np.array([p_old[0], p_new[1]])
                blocked = True
        g = self.ground(p_new[0])
        if p_new[1] - POT_RADIUS < g:
            p_new = np.array([p_new[0], g + POT_RADIUS])
            blocked = True
        return p_new, blocked

    def _physics(self, target: np.ndarray) -> None:
        r = np.linalg.norm(target)
        if r > self.reach:
            target = target * (self.reach / r)
        self.target = target
        step = target - self.d
        n = np.linalg.norm(step)
        max_step = HAMMER_SPEED * DT
        if n > max_step:
            step = step * (max_step / n)
        d_old = self.d
        d_new = d_old + step
        p_old = self.p.copy()

        if self.anchor is not None:
            # Planted: the hammer stays put and the arm moves the pot.
            p_new, blocked = self._resolve_pot(p_old, self.anchor - d_new)
            v = (p_new - p_old) / DT
            if blocked:
                # Pot can't go there; the hammer slides instead. Unplant if it left the ground.
                hw = p_new + d_new
                self.anchor = hw if self._plantable(hw) else None
                v[1] = max(v[1], 0.0)
        else:
            v = self.v.copy()
            v[1] -= GRAVITY * DT
            p_new, blocked = self._resolve_pot(p_old, p_old + v * DT)
            if blocked:
                if p_new[1] > p_old[1] + v[1] * DT:  # hit the ground from above
                    v[1] = 0.0
                    v[0] *= 0.85
                if p_new[0] == p_old[0]:  # hit a wall
                    v[0] = 0.0
            hw = p_new + d_new
            if self._plantable(hw):
                self.anchor = hw.copy()

        speed = np.linalg.norm(v)
        if speed > MAX_SPEED:
            v = v * (MAX_SPEED / speed)
        a_old = math.atan2(d_old[1], d_old[0])
        a_new = math.atan2(d_new[1], d_new[0])
        self.w = math.degrees(math.remainder(a_new - a_old, 2 * math.pi)) / DT
        self.p, self.v, self.d = p_new, v, d_new
        self.t += DT
        # water: death, and DEATH_FRAMES later the game puts the player back at its spawn
        if self.dying:
            self.dying -= 1
            if self.dying == 0:
                self.p = np.array([SPAWN_X, self.ground(SPAWN_X) + POT_RADIUS])
                self.v = np.zeros(2)
                self.anchor = None
        elif self.p[0] < WATER_X and self._on_ground(self.p):
            self.deaths += 1
            self.dying = DEATH_FRAMES
        self.n += 1

    def _frame(self) -> Frame:
        return Frame(
            frame=self.n, time=self.t,
            pot_x=float(self.p[0]), pot_y=float(self.p[1]),
            pot_vx=float(self.v[0]), pot_vy=float(self.v[1]), pot_w=float(self.w),
            hammer_dx=float(self.d[0]), hammer_dy=float(self.d[1]),
            target_dx=float(self.target[0]), target_dy=float(self.target[1]),
            hammer_contact=int(self.anchor is not None),
            pot_contact=int(self._on_ground(self.p)),
            cmd_ack=0,
            deaths=self.deaths, dying=int(self.dying > 0),
        )


def mock_sections(steps: Sequence[Tuple[float, float]] = DEFAULT_STEPS):
    """One section per ledge: start at rest in the middle of a ledge, goal = middle of the next
    one, waypoints just before the riser and just over its edge (the route bends over the lip)."""
    from .sections import Goal, Section

    ledges = list(steps)
    xs = [-1.5] + [sx for sx, _ in ledges[1:]]  # left edge of each ledge (first one: just a start area)
    out = []
    for k in range(len(ledges) - 1):
        h0, h1 = ledges[k][1], ledges[k + 1][1]
        x0 = (xs[k] + xs[k + 1]) / 2 if k > 0 else 1.5
        edge = xs[k + 1]
        x1 = edge + 1.5
        out.append(Section(
            name=f"ledge{k + 1}",
            start_pos=(x0, h0 + POT_RADIUS),
            waypoints=[(edge - 0.6, h0 + POT_RADIUS + 0.3), (edge + 0.4, h1 + POT_RADIUS + 0.3)],
            goal=Goal(center=(x1, h1 + POT_RADIUS), radius=0.7),
        ))
    return out


def mock_points(steps: Sequence[Tuple[float, float]] = DEFAULT_STEPS):
    """Ordered rest poses along the whole mock staircase (what a points file holds in the real game):
    the middle of each ledge, and a spot just before each riser. 13 points for 6 ledges."""
    ledges = list(steps)
    pts = [(1.5, ledges[0][1] + POT_RADIUS)]
    for k in range(1, len(ledges)):
        edge = ledges[k][0]
        pts.append((edge - 0.6, ledges[k - 1][1] + POT_RADIUS))  # at the foot of the riser
        pts.append((edge + 1.5, ledges[k][1] + POT_RADIUS))  # on the new ledge
    return pts


def make_mock_env(cfg: Optional[EnvConfig] = None, seed: int = 0, section=None):
    """section: a Section, a mock section name like "ledge1", or None for the height-only task."""
    from .env import GOIEnv

    cfg = cfg or EnvConfig(max_steps=200, stall_steps=60, pos_center=(9.0, 4.0), pos_scale=(10.0, 5.0))
    if isinstance(section, str):
        section = {s.name: s for s in mock_sections()}[section]
    return GOIEnv(MockBackend(cfg, seed=seed), cfg, section=section, seed=seed)
