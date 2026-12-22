"""Gym-style environment around a Backend (real game or mock).

    env = GOIEnv(backend, cfg, section=None)
    obs = env.reset()
    obs, reward, terminated, truncated, info = env.step(action)

Same return shape as gymnasium, without depending on it.
terminated: reached the goal (and slower than the goal's max_speed, if it has one), or died.
            The learner does not bootstrap past it.
truncated:  hit max_steps (or, if enabled, no new best progress for stall_steps steps). The learner bootstraps.
Falling, moving left or leaving the route never ends an episode.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from .actions import OffsetTracker
from .config import EnvConfig
from .features import observe
from .protocol import Frame
from .reward import RewardShaper


@dataclass
class ResetSpec:
    """What a backend needs to start an episode."""
    slot: str  # mod checkpoint slot (real game)
    start_pos: Optional[Tuple[float, float]]  # pot position of that slot (mock uses it)
    pot_offset: Tuple[float, float]  # start jitter, world units
    hammer_target: Tuple[float, float]  # hammer target relative to the pot during settling


class GOIEnv:
    def __init__(self, backend, cfg: EnvConfig, section=None, seed: int = 0):
        self.backend = backend
        self.cfg = cfg
        self.section = section
        if section is not None:
            # scale positions to the section's own bounding box so they land in about [-1, 1]
            cfg.pos_center, cfg.pos_scale = section.bounds()
            self._progress_scale = float(section.route.length)
        else:
            self._progress_scale = float(cfg.pos_scale[1])
        self.targets = cfg.action_targets()
        self.shaper = RewardShaper(cfg, section)
        self.rng = np.random.default_rng(seed)
        self.offsets = OffsetTracker(resync=cfg.resync_offset) if cfg.action_mode == "offset" else None
        self.frame: Optional[Frame] = None
        self.steps = 0

    def set_bounds(self, pos_center: Tuple[float, float], pos_scale: Tuple[float, float], progress_scale: float) -> None:
        """Set shared observation scaling across multiple sections."""
        self.cfg.pos_center = pos_center
        self.cfg.pos_scale = pos_scale
        self._progress_scale = float(progress_scale)

    def set_section(self, section) -> None:
        """Switch the task for the next episode (curriculum). Position and progress scaling stay as set by
        the constructor or set_bounds(), so observations mean the same thing in every episode."""
        self.section = section
        self.shaper.section = section

    def _obs(self, frame: Frame, gap: float = 0.0) -> np.ndarray:
        base = observe(frame, self.cfg)
        norm_gap = float(np.clip(gap / max(self._progress_scale, 1e-6), 0.0, 1.0))
        return np.append(base, np.float32(norm_gap))

    @property
    def num_actions(self) -> int:
        return len(self.targets)

    @property
    def obs_dim(self) -> int:
        return self.cfg.obs_dim+1

    def _reset_spec(self) -> ResetSpec:
        c, j = self.cfg, self.cfg.start_jitter
        off = (float(self.rng.uniform(-j, j)), float(self.rng.uniform(-j, j))) if j > 0 else (0.0, 0.0)
        r = c.hammer_jitter * c.hammer_reach * math.sqrt(self.rng.uniform())
        th = self.rng.uniform(0, 2 * math.pi)
        hammer = (r * math.cos(th), r * math.sin(th))
        if self.section is None:
            return ResetSpec(c.reset_slot, None, off, hammer)
        return ResetSpec(self.section.start_slot, self.section.start_pos, off, hammer)

    def reset(self) -> np.ndarray:
        self.frame = self.backend.reset(self._reset_spec())
        if self.offsets is not None:
            self.offsets.reset()
        self.shaper.reset(self.frame)
        self._deaths0 = self.frame.deaths
        self.steps = 0
        self._stall_best = self.shaper.best
        self._stall_since = 0
        return self._obs(self.frame, 0.0)

    def _success(self, fr: Frame) -> bool:
        return self.section is not None and self.section.in_goal(fr.pot_x, fr.pot_y, fr.pot_vx, fr.pot_vy)

    def step(self, action: int):
        assert self.frame is not None, "call reset() first"
        tx, ty = self.targets[int(action)]
        start = self.frame
        fr = start
        frames = 0
        success = False
        died = False
        delta = None
        if self.offsets is not None:
            # dLearn.py: one relative mouse delta to the new offset, then leave the mouse alone
            delta = self.offsets.delta_for((tx, ty), start)
            self.backend.mouse_move(*delta)
        # Hold for hold_time_s of game time, so it doesn't depend on frame rate or timeScale.
        while True:
            fr = self.backend.wait_frame() if self.offsets is not None else self.backend.step_frame(tx, ty)
            frames += 1
            self.shaper.track(fr)
            if self._success(fr):
                success = True  # reached the checkpoint: end now
                break
            if fr.deaths > self._deaths0 or fr.dying or self.shaper.is_dead(fr):
                died = True  # real death (the game is about to reset the player), or fell out of the section
                break
            if fr.time - start.time >= self.cfg.hold_time_s:
                break
        self.frame = fr
        if self.offsets is not None:
            self.offsets.learn(delta, start, fr)
        self.steps += 1
        ri = self.shaper.step(fr, success, died)
        if ri.best_progress >= self._stall_best + self.cfg.stall_min_gain:
            self._stall_best, self._stall_since = ri.best_progress, 0
        else:
            self._stall_since += 1
        terminated = ri.success or ri.died
        stalled = self.cfg.stall_steps is not None and self._stall_since >= self.cfg.stall_steps
        truncated = (not terminated) and (self.steps >= self.cfg.max_steps or stalled)
        info = {
            "frame": fr,
            "prev_frame": start,
            "frames_held": frames,
            "height": fr.pot_y,
            "best_height": ri.best_height,
            "progress": ri.progress,
            "best_progress": ri.best_progress,
            "success": ri.success,
            "died": ri.died,
            "falls": ri.falls,
            "falls_penalized": ri.falls_penalized,
            "stalled": bool(truncated and stalled),
            "off_route": ri.off_route,
            "shaping": ri.shaping,
            "max_bonus": ri.max_bonus,
        }
        gap = max(0.0, float(ri.best_progress - ri.progress))
        return self._obs(fr, gap), float(ri.reward), terminated, truncated, info

    def close(self) -> None:
        self.backend.close()