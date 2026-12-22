from __future__ import annotations

import math
import os
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Tuple


def default_io_dir() -> str:
    return os.environ.get("GOI_IO_DIR", os.path.join(os.getcwd(), "agent_io"))


@dataclass
class EnvConfig:
    io_dir: str = field(default_factory=default_io_dir)
    frame_timeout_s: float = 2.0

    action_mode: str = "offset"
    num_angles: int = 8
    pixel_radii: Tuple[float, ...] = (100.0, 800.0)
    recenter_cursor: str = "episode"
    edge_margin_px: int = 300
    resync_offset: bool = False
    radii: Tuple[float, ...] = (0.5, 1.0)
    hammer_reach: float = 2.0
    hold_time_s: float = 0.16

    obs_mode: str = "basic"
    pos_center: Tuple[float, float] = (0.0, 0.0)
    pos_scale: Tuple[float, float] = (20.0, 20.0)
    vel_scale: float = 10.0
    angvel_scale: float = 360.0

    gamma: float = 0.99
    progress_shaping: float = 0.1
    new_max_bonus: float = 0.2
    success_bonus: float = 15.0
    fall_threshold: float = 3.0
    fall_penalty: float = 0.0
    death_penalty: float = 3.0
    death_below_start: Optional[float] = None
    death_behind_start: Optional[float] = None
    death_settle_s: float = 1.0
    step_penalty: float = .0001

    max_steps: int = 3000
    stall_steps: Optional[int] = None
    stall_min_gain: float = 0.1
    reset_slot: str = "default"
    settle_time_s: float = 0.3
    settle_max_s: float = 3.0
    rest_speed: float = 0.2
    start_jitter: float = 0.05
    hammer_jitter: float = 0.3
    time_scale: Optional[float] = None

    pixels_per_unit: float = 60.0
    mouse_gain: float = 0.7
    max_mouse_step: int = 200

    @property
    def num_actions(self) -> int:
        return len(self.action_targets())

    @property
    def obs_dim(self) -> int:
        return {"basic": 11}[self.obs_mode]

    def action_targets(self) -> List[Tuple[float, float]]:
        if self.action_mode == "offset":
            out = []
            for k in range(self.num_angles):
                th = 2 * math.pi * k / self.num_angles
                for r in self.pixel_radii:
                    out.append((r * math.cos(th), -r * math.sin(th)))
            return out
        if self.action_mode != "closed_loop":
            raise ValueError(f"action_mode must be 'offset' or 'closed_loop', not {self.action_mode!r}")
        out = []
        for r in self.radii:
            for k in range(self.num_angles):
                th = 2 * math.pi * k / self.num_angles
                out.append((r * self.hammer_reach * math.cos(th), r * self.hammer_reach * math.sin(th)))
        return out


@dataclass
class DQNConfig:
    hidden: Tuple[int, ...] = (128, 128)
    lr: float = 1e-4
    gamma: float = 0.95
    batch_size: int = 64
    buffer_size: int = 100_000
    learning_starts: int = 1_000
    train_every: int = 4
    target_update_every: int = 1_000
    double_dqn: bool = True
    grad_clip: float = 1.0
    eps_start: float = 1.0
    eps_end: float = 0.05
    eps_decay_steps: int = 20_000
    seed: int = 0

    def epsilon(self, step: int) -> float:
        return self.eps_end + (self.eps_start - self.eps_end) * math.exp(
            -step / max(1, self.eps_decay_steps)
        )


@dataclass
class DTQNConfig(DQNConfig):
    hidden: Tuple[int, ...] = (128,)
    d_model: int = 128
    num_heads: int = 4
    num_layers: int = 2
    ffn_dim: int = 256
    dropout: float = 0.0
    transformer_gate: str = "gru"
    pos_enc: str = "learned"
    context_len: int = 16
    burn_in: int = 0
    batch_size: int = 32
    tau: float = 0.0
    weight_decay: float = 1e-4
    adam_eps: float = 1e-4
    obs_clip: float = 5.0
    huber_beta: float = 1.0
    value_rescale: bool = True
    value_rescale_eps: float = 1e-3
    bootstrap_on_truncation: bool = False

    def __post_init__(self) -> None:
        if self.context_len < 1:
            raise ValueError(f"context_len must be >= 1, got {self.context_len}.")
        if not (0 <= self.burn_in < self.context_len):
            raise ValueError(
                f"burn_in must satisfy 0 <= burn_in < context_len ({self.context_len}), got {self.burn_in}."
            )
        if self.d_model < 1 or self.num_heads < 1 or self.d_model % self.num_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be positive and divisible by num_heads ({self.num_heads})."
            )
        if self.num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {self.num_layers}.")
        if self.ffn_dim < 1:
            raise ValueError(f"ffn_dim must be >= 1, got {self.ffn_dim}.")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(f"dropout must satisfy 0 <= dropout < 1, got {self.dropout}.")
        if self.transformer_gate not in ("gru", "res"):
            raise ValueError(
                f"transformer_gate must be 'gru' or 'res', got {self.transformer_gate!r}."
            )
        if self.pos_enc not in ("learned", "sinusoidal"):
            raise ValueError(f"pos_enc must be 'learned' or 'sinusoidal', got {self.pos_enc!r}.")


def to_dict(cfg) -> dict:
    return asdict(cfg)