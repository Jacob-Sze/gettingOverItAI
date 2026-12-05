"""Reward for one macro-action step.

    r = gamma * Phi(s') - Phi(s)     physics-aware potential-based shaping
      + new_max_bonus * (progress beyond the best so far this episode)
      + success_bonus                reached the goal (section mode)
      + hammer_contact_bonus         new hammer contact that generates route-aligned impulse
      - death_penalty                real death (episode ends)
      - fall_penalty                 optional, off by default
      - impact_penalty               optional, off by default (hard-landing speed)
      - step_penalty                 optional, off by default

Progress is the arc length along the route (start -> waypoints -> goal), or pot height without a
section. Phi(s) augments progress with upward ballistic energy (equivalent height from vy > 0) and
clamped velocity along the local route tangent so launches receive immediate credit while mid-air
coasting nets zero extra reward.

The potential of the next state is at least the goal's at success and never exceeds 0 or the
current potential at death, so reaching the goal is not a drop and dying never beats staying alive.
A death step pays no new-best or hammer bonus. Potential-based shaping (Ng, Harada & Russell 1999)
leaves the optimal policy unchanged and nets nothing for oscillating in place.

A fall is an airborne phase that lands at least fall_threshold below its highest point.
fall_penalty is charged only if the landing is no further along the route than that point, so
going over an obstacle and dropping down its far side is never penalized.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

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
    hammer_bonus: float = 0.0
    hammer_work: float = 0.0  # positive route-aligned delta-v generated while hammer was grounded
    impact_speed: float = 0.0  # accumulated downward landing speed above impact_threshold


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
        self._prev_phi = 0.0

        # Per-frame physics state
        self._last_frame: Optional[Frame] = None
        self._prev_pos: Optional[Tuple[float, float]] = None
        self._pot_vx = 0.0
        self._pot_vy = 0.0
        self._prev_v_par = 0.0

        # Fall, impact, and hammer-impulse tracking
        self._peak: Optional[Tuple[float, float]] = None  # (height, progress) at top of airborne phase
        self._was_supported = True
        self._falls = 0
        self._falls_penalized = 0
        self._impact_speed = 0.0
        self._prev_hammer_contact = False
        self._new_hammer_contact = False
        self._hammer_work = 0.0

    # --- physics config helpers (safe defaults if fields are not yet in EnvConfig) ---
    @property
    def _gravity(self) -> float:
        return float(getattr(self.cfg, "gravity", 9.81))

    @property
    def _frame_dt(self) -> float:
        return float(getattr(self.cfg, "frame_dt", 1.0 / 60.0))

    @property
    def _energy_alpha(self) -> float:
        return float(getattr(self.cfg, "energy_alpha", 0.7))

    @property
    def _vel_shaping(self) -> float:
        return float(getattr(self.cfg, "vel_shaping", 0.1 * self.cfg.progress_shaping))

    @property
    def _vel_clip(self) -> float:
        return float(getattr(self.cfg, "vel_clip", 10.0))

    # --- progress, kinematics, and potential ---
    def measure(self, fr: Frame, update_hint: bool = True) -> Tuple[float, float]:
        """(progress, distance from route) for a frame."""
        if self.section is None:
            return fr.pot_y, 0.0
        s, seg, d = self.section.route.project((fr.pot_x, fr.pot_y), hint=self.seg)
        if update_hint:
            self.seg = seg
        return s + self.section.progress_offset, d  # offset: curriculum episodes measure along the whole route

    def _route_tangent(self) -> Tuple[float, float]:
        """Unit tangent along the current route segment (straight up in height mode)."""
        if self.section is None or len(self.section.route.seg_len) == 0:
            return (0.0, 1.0)
        route = self.section.route
        seg = max(0, min(self.seg, len(route.seg_len) - 1))
        (ax, ay), (bx, by) = route.points[seg], route.points[seg + 1]
        L = max(route.seg_len[seg], 1e-6)
        return ((bx - ax) / L, (by - ay) / L)

    def _route_velocity(self) -> float:
        tx, ty = self._route_tangent()
        return self._pot_vx * tx + self._pot_vy * ty

    def _update_kinematics(self, fr: Frame) -> float:
        """Update pot velocity from frame data; returns previous vertical velocity for impact checks."""
        if fr is self._last_frame:
            return self._pot_vy
        prev_vy = self._pot_vy
        if hasattr(fr, "pot_vx"):
            self._pot_vx = float(fr.pot_vx)
        elif self._prev_pos is not None:
            self._pot_vx = (fr.pot_x - self._prev_pos[0]) / max(self._frame_dt, 1e-6)
        self._pot_vy = float(fr.pot_vy)
        self._prev_pos = (fr.pot_x, fr.pot_y)
        self._last_frame = fr
        return prev_vy

    def phi(
        self,
        progress: float,
        pot_vy: Optional[float] = None,
        v_par: Optional[float] = None,
    ) -> float:
        k = self.cfg.progress_shaping
        x = (progress - self.y0) if self.section is None else progress

        vy = self._pot_vy if pot_vy is None else pot_vy
        e_height = self._energy_alpha * (max(0.0, vy) ** 2) / (2.0 * max(self._gravity, 1e-6))

        vp = self._route_velocity() if v_par is None else v_par
        vel_term = self._vel_shaping * float(np.clip(vp, -self._vel_clip, self._vel_clip))

        return k * (x + e_height) + vel_term

    def _terminal_phi(self, prog: float, success: bool, died: bool) -> float:
        """Potential of the next state: at least the goal's at success, never above 0 or current at death."""
        cur = self.phi(prog)
        if self.section is None:
            return min(0.0, cur) if died else cur
        if success:
            goal_phi = self.phi(
                self.section.progress_offset + self.section.route.length,
                pot_vy=0.0,
                v_par=0.0,
            )
            return max(goal_phi, cur)
        return min(0.0, cur) if died else cur

    def reset(self, fr: Frame) -> None:
        self.seg = 0
        self.y0 = fr.pot_y
        self.p0 = (fr.pot_x, fr.pot_y)
        if self.section is not None:
            _, self.seg, _ = self.section.route.project((fr.pot_x, fr.pot_y))
        self.progress, _ = self.measure(fr)
        self.best = self.progress
        self.best_height = fr.pot_y

        self._last_frame = fr
        self._prev_pos = (fr.pot_x, fr.pot_y)
        self._pot_vx = float(getattr(fr, "pot_vx", 0.0))
        self._pot_vy = float(fr.pot_vy)
        self._prev_v_par = self._route_velocity()
        self._prev_phi = self.phi(self.progress)

        self._peak = None
        self._was_supported = self.supported(fr)
        self._falls = self._falls_penalized = 0
        self._impact_speed = 0.0
        self._prev_hammer_contact = fr.hammer_contact == 1
        self._new_hammer_contact = False
        self._hammer_work = 0.0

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
            L = max(route.seg_len[0], 1e-6)
            d = -((fr.pot_x - self.p0[0]) * (bx - ax) + (fr.pot_y - self.p0[1]) * (by - ay)) / L
            if d > behind:
                return True
        return False

    # --- per frame: fall, impact, and productive hammer-contact detection ---
    @staticmethod
    def supported(fr: Frame) -> bool:
        if fr.pot_contact == -1 and fr.hammer_contact == -1:
            return fr.pot_vy > -1.0  # no contact info: treat "not falling fast" as supported
        return fr.pot_contact == 1 or fr.hammer_contact == 1

    def _update_hammer_contact(self, fr: Frame) -> None:
        contact = fr.hammer_contact == 1
        if contact and not self._prev_hammer_contact:
            self._new_hammer_contact = True
        self._prev_hammer_contact = contact

    def _accumulate_hammer_work(self, fr: Frame) -> None:
        v_par = self._route_velocity()
        if fr.hammer_contact == 1:
            dv_par = v_par - self._prev_v_par
            if dv_par > 0.0:
                self._hammer_work += dv_par
        self._prev_v_par = v_par

    def track(self, fr: Frame) -> None:
        """Call on every game frame. Records falls, impacts, and productive hammer impulse."""
        assert self.best_height is not None, "call reset() first"
        self._update_hammer_contact(fr)
        prog, _ = self.measure(fr)
        self.best_height = max(self.best_height, fr.pot_y)

        prev_vy = self._update_kinematics(fr)
        self._accumulate_hammer_work(fr)

        sup = self.supported(fr)
        if not sup:
            if self._peak is None or fr.pot_y > self._peak[0]:
                self._peak = (fr.pot_y, prog)
        else:
            if not self._was_supported:
                impact = max(0.0, -prev_vy)
                if impact >= float(getattr(self.cfg, "impact_threshold", 4.0)):
                    self._impact_speed += impact
            if self._peak is not None:
                peak_y, peak_prog = self._peak
                if peak_y - fr.pot_y >= self.cfg.fall_threshold:
                    self._falls += 1
                    if prog <= peak_prog + PROGRESS_EPS:
                        self._falls_penalized += 1
                self._peak = None
        self._was_supported = sup

    def progress_gap(self, scale: float) -> float:
        if self.best is None:
            return 0.0
        return float(np.clip((self.best - self.progress) / max(scale, 1e-6), 0.0, 1.0))

    # --- one macro-action ---
    def step(self, fr: Frame, success: bool = False, died: bool = False) -> RewardInfo:
        c = self.cfg
        assert self.best is not None and self.best_height is not None, "call reset() first"

        # Measure first so self.seg is current for route-tangent velocity
        prog, dist = self.measure(fr)
        self.progress = prog

        # Only update per-frame physics if step() received a frame not already seen by track()
        if fr is not self._last_frame:
            self._update_hammer_contact(fr)
            self._update_kinematics(fr)
            self._accumulate_hammer_work(fr)

        bonus = 0.0
        require_sup = bool(getattr(c, "require_supported_for_best", False))
        can_claim_best = (not died) and (not require_sup or self.supported(fr) or success)
        if prog > self.best and can_claim_best:
            bonus = c.new_max_bonus * (prog - self.best)
            self.best = prog
        self.best_height = max(self.best_height, fr.pot_y)

        falls, pen = self._falls, self._falls_penalized
        hammer_work = self._hammer_work
        impact_speed = self._impact_speed
        new_hammer = self._new_hammer_contact

        self._falls = self._falls_penalized = 0
        self._hammer_work = 0.0
        self._impact_speed = 0.0
        self._new_hammer_contact = False

        hammer_bonus = 0.0
        min_impulse = float(getattr(c, "min_hammer_impulse", 0.5))
        if new_hammer and not died and hammer_work >= min_impulse:
            hammer_bonus = float(getattr(c, "hammer_contact_bonus", 0.0))

        impact_pen = float(getattr(c, "impact_penalty", 0.0)) * impact_speed

        next_phi = self._terminal_phi(prog, success, died)
        shaping = c.gamma * next_phi - self._prev_phi
        self._prev_phi = next_phi

        r = shaping + bonus + hammer_bonus - c.step_penalty - c.fall_penalty * pen - impact_pen
        if success:
            r += c.success_bonus
        elif died:
            r -= c.death_penalty

        return RewardInfo(
            reward=r,
            shaping=shaping,
            max_bonus=bonus,
            falls=falls,
            falls_penalized=pen,
            success=success,
            died=died,
            progress=prog,
            best_progress=self.best,
            best_height=self.best_height,
            off_route=dist,
            hammer_bonus=hammer_bonus,
            hammer_work=hammer_work,
            impact_speed=impact_speed,
        )