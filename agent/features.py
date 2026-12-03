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
    angle_rad = math.radians(fr.hammer_angle)
    obs = [
        math.sin(angle_rad),
        math.cos(angle_rad),
        fr.hammer_w / cfg.angvel_scale,
        float(fr.hammer_contact == 1),
        float(fr.pot_contact == 1),
        _nz(fr.hammer_dx) / reach,
        _nz(fr.hammer_dy) / reach,
    ]
    return np.clip(np.asarray(obs, dtype=np.float32), -CLIP, CLIP)