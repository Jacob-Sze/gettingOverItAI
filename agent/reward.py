"""Reward for one macro-action step.

    r = gamma * Phi(s') - Phi(s)     potential-based shaping on progress
      + new_max_bonus * (progress beyond the best so far this episode)
      + success_bonus                reached the goal (section mode)
      - death_penalty                real death (episode ends)
      - fall_penalty                 optional, off by default
      - step_penalty                 optional, off by default

Progress is the arc length along the route (start -> waypoints -> goal), so Phi(s) = k * progress
is never negative. Without a section, progress is the pot height. The potential of the next
state is the goal's at success and 0 at death (the lowest), so reaching the goal is not a drop and
dying never beats staying alive. A death step pays no new-best bonus. Potential-based shaping
(Ng, Harada & Russell 1999) leaves the optimal policy unchanged and nets nothing for going back
and forth, and the new-best bonus pays each unit of progress only once per episode.

A fall is an airborne phase that lands at least fall_threshold below its highest point.
fall_penalty is charged only if the landing is no further along the route than that point, so
going over an obstacle and dropping down its far side is never penalized.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

from .config import EnvConfig
from .protocol import Frame

PROGRESS_EPS = 0.05  # landing must be this much further along the route to count as forward


@dataclass
class RewardInfo:
    reward: float
    shaping: float
    max_bonus: float
    falls: int  # big drops that landed during this step
    falls_penalized: int  # of those, the ones with no forward route progress
    success: bool
    died: bool
    progress: float
    best_progress: float
    best_height: float
    off_route: float  # distance from the route (0 in height mode); logged only, never ends an episode


class RewardShaper:
    def __init__(self, cfg: EnvConfig, section=None):
        self.cfg = cfg
        self.section = section
        self.best: Optional[float] = None  # best progress
        self.best_height: Optional[float] = None
        self.y0 = 0.0
        self.p0 = (0.0, 0.0)
        self.seg = 0
        self.progress = 0.0
        self._peak: Optional[Tuple[float, float]] = None  # (height, progress) at the top of the current airborne phase
        self._falls = 0
        self._falls_penalized = 0

    # --- progress and potential ---
    def measure(self, fr: Frame, update_hint: bool = True):
        """(progress, distance from route) for a frame."""
        if self.section is None:
            return fr.pot_y, 0.0
        s, seg, d = self.section.route.project((fr.pot_x, fr.pot_y), hint=self.seg)
        if update_hint:
            self.seg = seg
        return s + self.section.progress_offset, d  # offset: curriculum episodes measure along the whole route

    def phi(self, progress: float) -> float:
        k = self.cfg.progress_shaping
        if self.section is None:
            return k * (progress - self.y0)
        return k * progress

    def _terminal_phi(self, prog: float, success: bool, died: bool) -> float:
        """Potential of the next state: the goal's at success, the minimum at death."""
        if self.section is None:
            return min(0.0, self.phi(prog)) if died else self.phi(prog)
        k = self.cfg.progress_shaping
        if success:
            return k * (self.section.progress_offset + self.section.route.length)
        return 0.0 if died else self.phi(prog)

    def reset(self, fr: Frame) -> None:
        self.seg = 0
        self.y0 = fr.pot_y
        self.p0 = (fr.pot_x, fr.pot_y)
        if self.section is not None:
            _, self.seg, _ = self.section.route.project((fr.pot_x, fr.pot_y))
        self.progress, _ = self.measure(fr)
        self.best = self.progress
        self.best_height = fr.pot_y
        self._peak = None
        self._falls = self._falls_penalized = 0

    # --- death: fell out of the section ---
    def _limit(self, name: str) -> Optional[float]:
        v = getattr(self.section, name, None) if self.section is not None else None
        return v if v is not None else getattr(self.cfg, name)

    def is_dead(self, fr: Frame) -> bool:
        below = self._limit("death_below_start")
        if below is not None and fr.pot_y < self.y0 - below:
            return True
        behind = self._limit("death_behind_start")
        if behind is not None and self.section is not None:
            # measured from the actual (jittered) start, along the route's first direction
            route = self.section.route
            (ax, ay), (bx, by) = route.points[0], route.points[1]
            L = route.seg_len[0]
            d = -((fr.pot_x - self.p0[0]) * (bx - ax) + (fr.pot_y - self.p0[1]) * (by - ay)) / L
            if d > behind:
                return True
        return False

    # --- per frame: fall detection ---
    @staticmethod
    def supported(fr: Frame) -> bool:
        if fr.pot_contact == -1 and fr.hammer_contact == -1:
            return fr.pot_vy > -1.0  # no contact info: treat "not falling fast" as supported
        return fr.pot_contact == 1 or fr.hammer_contact == 1

    def track(self, fr: Frame) -> None:
        """Call on every game frame. Records falls; never ends anything."""
        prog, _ = self.measure(fr)
        self.best_height = max(self.best_height, fr.pot_y)
        if not self.supported(fr):
            if self._peak is None or fr.pot_y > self._peak[0]:
                self._peak = (fr.pot_y, prog)
            return
        if self._peak is not None:
            peak_y, peak_prog = self._peak
            if peak_y - fr.pot_y >= self.cfg.fall_threshold:
                self._falls += 1
                if prog <= peak_prog + PROGRESS_EPS:
                    self._falls_penalized += 1
            self._peak = None

    # --- one macro-action ---
    def step(self, fr: Frame, success: bool = False, died: bool = False) -> RewardInfo:
        c = self.cfg
        assert self.best is not None, "call reset() first"
        prev = self.progress
        prog, dist = self.measure(fr)
        self.progress = prog
        bonus = 0.0
        if prog > self.best:
            if not died:  # a death step never pays a bonus
                bonus = c.new_max_bonus * (prog - self.best)
            self.best = prog
        self.best_height = max(self.best_height, fr.pot_y)
        falls, pen = self._falls, self._falls_penalized
        self._falls = self._falls_penalized = 0
        shaping = c.gamma * self._terminal_phi(prog, success, died) - self.phi(prev)
        r = shaping + bonus - c.step_penalty - c.fall_penalty * pen
        if success:
            r += c.success_bonus
        elif died:
            r -= c.death_penalty
        return RewardInfo(r, shaping, bonus, falls, pen, success, died, prog, self.best, self.best_height, dist)
