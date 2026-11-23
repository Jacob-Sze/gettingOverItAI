"""Raw mod frame -> normalized observation vector."""

from __future__ import annotations

import math

import numpy as np

from .config import EnvConfig
from .protocol import Frame

CLIP = 3.0  # scales are rough, so allow some headroom past [-1, 1] but stop blow-ups


def _nz(v: float) -> float:
    return 0.0 if (v is None or math.isnan(v)) else v


def observe(fr: Frame, cfg: EnvConfig) -> np.ndarray:
    reach = cfg.hammer_reach
    obs = [
        (fr.pot_x - cfg.pos_center[0]) / cfg.pos_scale[0],
        (fr.pot_y - cfg.pos_center[1]) / cfg.pos_scale[1],
        fr.pot_vx / cfg.vel_scale,
        fr.pot_vy / cfg.vel_scale,
        fr.pot_w / cfg.angvel_scale,
        _nz(fr.hammer_dx) / reach,
        _nz(fr.hammer_dy) / reach,
    ]
    if cfg.obs_mode == "full":
        obs += [
            float(fr.hammer_contact == 1),
            float(fr.pot_contact == 1),
            _nz(fr.target_dx) / reach,
            _nz(fr.target_dy) / reach,
        ]
    return np.clip(np.asarray(obs, dtype=np.float32), -CLIP, CLIP)
