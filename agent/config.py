"""Every tunable number lives here, so experiments change one place.

World-unit scales (reach, position scales) are first guesses. Run
`python -m agent.actions --calibrate` against the real game and update them.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Tuple


def default_io_dir() -> str:
    # Same folder as the mod's AgentIO.Directory setting (BepInEx/config/*.cfg).
    return os.environ.get("GOI_IO_DIR", os.path.join(os.getcwd(), "agent_io"))


@dataclass
class EnvConfig:
    # --- I/O ---
    io_dir: str = field(default_factory=default_io_dir)
    frame_timeout_s: float = 2.0

    # --- macro-actions ---
    # "offset" (default): dLearn.py's scheme. An action is a mouse offset at one of num_angles
    #   angles and one of pixel_radii radii. One relative mouse delta (new offset minus the previous
    #   one) is sent at the start of the action, then the mouse is left alone for hold_time_s.
    #   800 counts is past the game's cap, so the hammer fully extends. No calibration needed.
    # "closed_loop": steer the hammer target every frame toward radii x hammer_reach (world units)
    #   using the target the mod reports. Needs pixels_per_unit and hammer_reach calibrated.
    action_mode: str = "offset"
    num_angles: int = 8  # x2 radii = 32 actions; fewer angles (e.g. 8) learn faster
    pixel_radii: Tuple[float, ...] = (100.0, 800.0)  # offset mode, mouse counts
    # Screen-edge guard (see actions.CursorGuard): "off", "episode" (recenter the cursor once per
    # episode, during the settle) or "edge" (also before a move that would hit a screen edge).
    recenter_cursor: str = "episode"
    edge_margin_px: int = 300
    resync_offset: bool = False  # offset mode: correct the tracked offset from the reported target (see actions.py)
    radii: Tuple[float, ...] = (0.5, 1.0)  # closed_loop mode, as a fraction of hammer_reach
    hammer_reach: float = 2.0  # world units, max |hammer - pot| (closed_loop; also scales hammer features)
    hold_time_s: float = 0.16  # how long each macro-action holds its target (~8 frames at 50 Hz)
                               # Game time, so it stays correct if timeScale changes.

    # --- observation ---
    # "basic": pot x, y, vx, vy, angvel + hammer dx, dy               (7 dims)
    # "full":  basic + hammer contact, pot contact + target dx, dy    (11 dims)
    obs_mode: str = "basic"
    pos_center: Tuple[float, float] = (0.0, 0.0)  # subtract before scaling (start of the section)
    pos_scale: Tuple[float, float] = (20.0, 20.0)  # world units -> ~[-1, 1]
    vel_scale: float = 10.0  # world units/s
    angvel_scale: float = 360.0  # degrees/s

    # --- reward ---
    # With a section, progress = arc length along its route and Phi = k * progress. Without one,
    # progress = height and Phi = k * (height - start height). See reward.py.
    gamma: float = 0.99  # must match the agent's gamma for shaping to be policy-invariant
    progress_shaping: float = 0.1  # k
    new_max_bonus: float = 0.2  # per unit of progress beyond the best this episode
    success_bonus: float = 15.0  # pot reaches the goal circle (sections only)
    # A fall (airborne phase landing >= fall_threshold below its highest point) is only counted in
    # the logs; fall_penalty is charged only if the landing made no forward progress.
    fall_threshold: float = 3.0
    fall_penalty: float = 0.0
    # Death ends the episode (terminal) with death_penalty. Real deaths come from the mod (touching
    # the water by the start). The optional checks below also count falling more than
    # death_below_start below the start, or death_behind_start behind it (against the route's first
    # direction), as death. Sections can override both.
    death_penalty: float = 3.0
    death_below_start: Optional[float] = None
    death_behind_start: Optional[float] = None
    death_settle_s: float = 1.0  # after a real death, let the game's own reset finish this long before ours
    step_penalty: float = .0001  # optional time cost per step

    # --- episodes ---
    max_steps: int = 3000  # ~3 min of game time
    stall_steps: Optional[int] = None  # opt in: truncate after this many steps with no new best progress
    stall_min_gain: float = 0.1  # progress gain (world units) that counts as "new best" for the stall check
    reset_slot: str = "default"  # slot used when there is no section
    settle_time_s: float = 0.3  # wait at least this long after a reset teleport
    settle_max_s: float = 3.0  # ... and until the pot is at rest, but no longer than this
    rest_speed: float = 0.2  # world units/s that counts as at rest after a reset
    start_jitter: float = 0.05  # pot start shifted by up to this many world units in x and y
    hammer_jitter: float = 0.3  # hammer start target: random point within this fraction of reach
    time_scale: Optional[float] = None  # e.g. 2.0; experimental

    # --- mouse control (real game only) ---
    pixels_per_unit: float = 60.0  # mouse counts per world unit of target movement (calibrate!)
    mouse_gain: float = 0.7  # fraction of the target error corrected per frame
    max_mouse_step: int = 200  # clip per-frame mouse delta (counts)

    @property
    def num_actions(self) -> int:
        return len(self.action_targets())

    @property
    def obs_dim(self) -> int:
        return {"basic": 11}[self.obs_mode]

    def action_targets(self) -> List[Tuple[float, float]]:
        """Index = action id.
        offset:      (dx, dy) mouse offset in counts, screen coordinates (y down).
        closed_loop: (dx, dy) hammer target relative to the pot, world units, y up."""
        if self.action_mode == "offset":
            out = []
            for k in range(self.num_angles):
                th = 2 * math.pi * k / self.num_angles
                for r in self.pixel_radii:
                    out.append((r * math.cos(th), -r * math.sin(th)))  # top-left origin: -y is up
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
    target_update_every: int = 1_000  # hard copy, in gradient updates for DTQN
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
    # Observation encoder before the Transformer; projects obs_dim -> d_model.
    hidden: Tuple[int, ...] = (128,)
    d_model: int = 128
    num_heads: int = 4
    num_layers: int = 2
    ffn_dim: int = 256
    dropout: float = 0.0
    transformer_gate: str = "gru"  # "gru" (GTrXL gating) or "res" (standard residual)
    pos_enc: str = "learned"       # "learned" or "sinusoidal"
    # Sliding context window: 16 steps * 0.16 s/step ≈ 2.56 s of swing history.
    context_len: int = 16
    # 0 = train on all intermediate positions (standard DTQN); >0 masks truncated mid-episode prefixes.
    burn_in: int = 0
    # Each batch item contributes (context_len - burn_in) = 16 TD targets -> 512 targets/update.
    batch_size: int = 32
    # Stabilization (value rescaling + hard target syncs)
    tau: float = 0.0  # 0.0 = hard target copy every target_update_every gradient updates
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