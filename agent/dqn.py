"""Clipped Double-DTQN (Esslinger et al. 2022; Parisotto et al. 2020; Fujimoto et al. 2018; Kapturowski et al. 2019).

CS 530 links:
- Twin causal Transformer networks Q_1(o_{<=t}, a) and Q_2(o_{<=t}, a) handle partial
  observability (POMDPs) over a sliding observation context while curbing max-bias
  overestimation via min(Q_1', Q_2').
- Pre-LayerNorm Transformer blocks with GTrXL GRU-style gating (initialized near identity)
  stabilize Transformer Q-learning without recurrent hidden-state drift.
- Intermediate Q-value training across all positions in each sampled window provides dense
  TD supervision for both short episode-start contexts and full-length sliding windows.
- Invertible value rescaling h(x) = sign(x)(sqrt(|x| + 1) - 1) + eps * x compresses TD
  targets without distorting argmax action selection.
- Hard target updates keyed on gradient updates (rather than fast Polyak tracking) break
  the moving-target bootstrapping feedback loop.
"""

from __future__ import annotations

from collections import deque
import math
import os
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import DQNConfig


def _rescale(x: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    return torch.sign(x) * (torch.sqrt(torch.abs(x) + 1.0) - 1.0) + eps * x


def _inv_rescale(y: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    u = (torch.sqrt(1.0 + 4.0 * eps * (torch.abs(y) + 1.0 + eps)) - 1.0) / (2.0 * eps)
    return torch.sign(y) * (u * u - 1.0).clamp(min=0.0)


def _sinusoidal_positions(max_len: int, d_model: int) -> torch.Tensor:
    pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(
        torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10_000.0) / d_model)
    )
    pe = torch.zeros(max_len, d_model, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div[: d_model // 2])
    return pe


class GRUGate(nn.Module):
    """GTrXL GRU-style gating layer (Parisotto et al. 2020; Esslinger et al. 2022).

    Positive bias_init makes z ~ 0 at initialization so the gate starts near identity.
    """

    def __init__(self, d_model: int, bias_init: float = 2.0):
        super().__init__()
        self.w_r = nn.Linear(d_model, d_model, bias=False)
        self.u_r = nn.Linear(d_model, d_model, bias=False)
        self.w_z = nn.Linear(d_model, d_model, bias=False)
        self.u_z = nn.Linear(d_model, d_model, bias=False)
        self.w_g = nn.Linear(d_model, d_model, bias=False)
        self.u_g = nn.Linear(d_model, d_model, bias=False)
        self.bg = nn.Parameter(torch.full((d_model,), bias_init))

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        r = torch.sigmoid(self.w_r(y) + self.u_r(x))
        z = torch.sigmoid(self.w_z(y) + self.u_z(x) - self.bg)
        h = torch.tanh(self.w_g(y) + self.u_g(r * x))
        return (1.0 - z) * x + z * h


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention using PyTorch scaled_dot_product_attention."""

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads}).")
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.dropout = dropout
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (B, H, T, Dh)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        return self.proj(out)


class TransformerBlock(nn.Module):
    """Pre-LN causal Transformer block with GTrXL GRU gating or standard residuals."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        ffn_dim: int,
        dropout: float = 0.0,
        gate: str = "gru",
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, num_heads, dropout=dropout)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
            nn.Dropout(dropout),
        )
        if gate == "gru":
            self.gate1: Optional[nn.Module] = GRUGate(d_model)
            self.gate2: Optional[nn.Module] = GRUGate(d_model)
        elif gate == "res":
            self.gate1 = None
            self.gate2 = None
        else:
            raise ValueError(f"Unknown gate={gate!r}; expected 'gru' or 'res'.")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_out = self.drop1(self.attn(self.norm1(x)))
        x = self.gate1(x, attn_out) if self.gate1 is not None else x + attn_out
        ffn_out = self.ffn(self.norm2(x))
        x = self.gate2(x, ffn_out) if self.gate2 is not None else x + ffn_out
        return x


class TransformerQNetwork(nn.Module):
    """MLP encoder (with LayerNorm) + positional encoding -> Causal Transformer -> linear Q-head.

    Expects (B, T, obs_dim) with T <= context_len and returns q_values of shape (B, T, num_actions).
    """

    def __init__(
        self,
        obs_dim: int,
        num_actions: int,
        hidden: tuple[int, ...] = (128,),
        d_model: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        ffn_dim: int = 256,
        context_len: int = 16,
        dropout: float = 0.0,
        gate: str = "gru",
        pos_enc: str = "learned",
    ):
        super().__init__()
        self.d_model = d_model
        self.context_len = context_len
        self.pos_enc_type = pos_enc

        layers, last = [], obs_dim
        for h in hidden:
            layers += [nn.Linear(last, h), nn.LayerNorm(h), nn.ReLU()]
            last = h
        if last != d_model or not layers:
            layers += [nn.Linear(last, d_model), nn.LayerNorm(d_model)]
        self.encoder = nn.Sequential(*layers)

        if pos_enc == "learned":
            self.pos_emb = nn.Embedding(context_len, d_model)
            nn.init.normal_(self.pos_emb.weight, mean=0.0, std=0.02)
            self.register_buffer("sin_pos", None, persistent=False)
        elif pos_enc == "sinusoidal":
            self.pos_emb = None
            self.register_buffer("sin_pos", _sinusoidal_positions(context_len, d_model), persistent=False)
        else:
            raise ValueError(f"Unknown pos_enc={pos_enc!r}; expected 'learned' or 'sinusoidal'.")

        self.in_drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(d_model, num_heads, ffn_dim, dropout=dropout, gate=gate)
                for _ in range(num_layers)
            ]
        )
        self.out_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_actions)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        squeeze_time = x.ndim == 2
        if squeeze_time:
            x = x.unsqueeze(1)
        T = x.shape[1]
        if T > self.context_len:
            raise ValueError(f"Sequence length {T} exceeds context_len={self.context_len}.")

        z = self.encoder(x)
        if self.pos_emb is not None:
            positions = torch.arange(T, device=x.device)
            z = z + self.pos_emb(positions).unsqueeze(0)
        else:
            z = z + self.sin_pos[:T].unsqueeze(0)
        z = self.in_drop(z)

        for block in self.blocks:
            z = block(z)

        q = self.head(self.out_norm(z))
        if squeeze_time:
            q = q.squeeze(1)
        return q


class SequenceReplayBuffer:
    """Fixed-size circular buffer that samples contiguous observation chunks for DTQN."""

    def __init__(self, obs_dim: int, capacity: int, seed: int = 0):
        self.capacity = capacity
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)    # 1 = no bootstrap
        self.ep_ends = np.zeros(capacity, dtype=np.float32)  # 1 = terminated OR truncated
        self.idx = 0
        self.size = 0
        self.rng = np.random.default_rng(seed)

    def add(
        self,
        obs,
        action,
        reward,
        next_obs,
        terminated: bool,
        truncated: bool = False,
        bootstrap_on_truncation: bool = False,
    ) -> None:
        i = self.idx
        self.obs[i] = obs
        self.actions[i] = action
        self.rewards[i] = reward
        self.next_obs[i] = next_obs
        self.dones[i] = float(terminated if bootstrap_on_truncation else (terminated or truncated))
        self.ep_ends[i] = float(terminated or truncated)
        self.idx = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, context_len: int):
        """Return (obs_seq, actions, rewards, dones, mask, is_ep_start).

        obs_seq has shape (B, T+1, obs_dim) so cur_obs = obs_seq[:, :-1] and
        next_obs = obs_seq[:, 1:] provide exact aligned context windows of length <= T.
        """
        oldest = self.idx if self.size == self.capacity else 0
        max_start = self.size - context_len + 1
        starts = self.rng.integers(0, max_start, size=batch_size)
        ix = (oldest + starts[:, None] + np.arange(context_len)[None, :]) % self.capacity

        o = self.obs[ix]            # (B, T, obs_dim)
        a = self.actions[ix]        # (B, T)
        r = self.rewards[ix]        # (B, T)
        o2 = self.next_obs[ix]      # (B, T, obs_dim)
        d = self.dones[ix]          # (B, T)
        ep_ends = self.ep_ends[ix]  # (B, T)

        mask = np.ones((batch_size, context_len), dtype=np.float32)
        if context_len > 1:
            mask[:, 1:] = np.cumprod(1.0 - ep_ends[:, :-1], axis=1)

        obs_seq = np.concatenate([o, o2[:, -1:]], axis=1)
        has_mid_end = mask[:, -1] == 0.0
        if np.any(has_mid_end):
            rows = np.nonzero(has_mid_end)[0]
            last_valid = mask[rows].sum(axis=1).astype(np.int64) - 1
            obs_seq[rows, last_valid + 1] = o2[rows, last_valid]

        start_ix = ix[:, 0]
        prev_ix = (start_ix - 1) % self.capacity
        if self.size < self.capacity:
            is_ep_start = (start_ix == 0) | (self.ep_ends[prev_ix] == 1.0)
        else:
            is_ep_start = (start_ix != oldest) & (self.ep_ends[prev_ix] == 1.0)

        return obs_seq, a, r, d, mask, is_ep_start

    def __len__(self) -> int:
        return self.size

    def save(self, path: str) -> None:
        n = self.size
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            np.savez_compressed(
                f,
                obs=self.obs[:n],
                next_obs=self.next_obs[:n],
                actions=self.actions[:n],
                rewards=self.rewards[:n],
                dones=self.dones[:n],
                ep_ends=self.ep_ends[:n],
                idx=self.idx,
            )
        os.replace(tmp, path)

    def load(self, path: str) -> None:
        d = np.load(path)
        n = len(d["actions"])
        self.obs[:n], self.next_obs[:n] = d["obs"], d["next_obs"]
        self.actions[:n], self.rewards[:n], self.dones[:n] = d["actions"], d["rewards"], d["dones"]
        self.ep_ends[:n] = d["ep_ends"] if "ep_ends" in d else d["dones"]
        self.size = n
        self.idx = int(d["idx"]) % self.capacity


class DTQNAgent:
    def __init__(self, obs_dim: int, num_actions: int, cfg: DQNConfig, device: Optional[str] = None):
        self.cfg = cfg
        self.num_actions = num_actions
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        # Transformer hyperparameters (falls back cleanly to existing DRQNConfig field names)
        self.d_model = int(getattr(cfg, "d_model", getattr(cfg, "rnn_hidden", 128)))
        self.num_heads = int(getattr(cfg, "num_heads", 4))
        self.num_layers = int(getattr(cfg, "num_layers", getattr(cfg, "transformer_layers", 2)))
        self.ffn_dim = int(getattr(cfg, "ffn_dim", 2 * self.d_model))
        self.context_len = int(getattr(cfg, "context_len", getattr(cfg, "seq_len", 16)))
        self.dropout = float(getattr(cfg, "dropout", 0.0))
        self.gate = str(getattr(cfg, "transformer_gate", "gru"))
        self.pos_enc = str(getattr(cfg, "pos_enc", "learned"))
        # Optional loss masking of early truncated steps on mid-episode chunks (0 = full DTQN intermediate loss)
        self.burn_in = int(getattr(cfg, "burn_in", 0))

        self.tau = float(getattr(cfg, "tau", 0.0))
        self.target_update_every = int(getattr(cfg, "target_update_every", 1000))
        self.weight_decay = float(getattr(cfg, "weight_decay", 1e-4))
        self.adam_eps = float(getattr(cfg, "adam_eps", 1e-4))
        self.obs_clip = float(getattr(cfg, "obs_clip", 5.0))
        self.huber_beta = float(getattr(cfg, "huber_beta", 1.0))
        self.value_rescale = bool(getattr(cfg, "value_rescale", True))
        self.value_rescale_eps = float(getattr(cfg, "value_rescale_eps", 1e-3))
        self.bootstrap_on_truncation = bool(getattr(cfg, "bootstrap_on_truncation", False))

        self.steps = 0
        self.updates = 0
        self.eps_boost = 0.0
        self.eps_boost_decay = 0.0
        self._context: deque[np.ndarray] = deque(maxlen=self.context_len)
        self._loaded = False
        self._build(obs_dim)

    def epsilon(self) -> float:
        return min(1.0, self.cfg.epsilon(self.steps) + self.eps_boost)

    def bump_epsilon(self, amount: float = 0.25, max_eps: float = 0.7, decay_steps: int = 2_000) -> float:
        base = self.cfg.epsilon(self.steps)
        target = min(max_eps, self.epsilon() + amount)
        self.eps_boost = max(self.eps_boost, target - base)
        self.eps_boost_decay = self.eps_boost / max(1, decay_steps)
        return self.epsilon()

    def reset_context(self) -> None:
        """Clear the sliding observation window at the start of every episode."""
        self._context.clear()

    # Alias for drop-in compatibility with DRQN training/eval loops
    reset_hidden = reset_context

    def _make_net(self, obs_dim: int) -> TransformerQNetwork:
        return TransformerQNetwork(
            obs_dim=obs_dim,
            num_actions=self.num_actions,
            hidden=self.cfg.hidden,
            d_model=self.d_model,
            num_heads=self.num_heads,
            num_layers=self.num_layers,
            ffn_dim=self.ffn_dim,
            context_len=self.context_len,
            dropout=self.dropout,
            gate=self.gate,
            pos_enc=self.pos_enc,
        ).to(self.device)

    def _build(self, obs_dim: int) -> None:
        self.obs_dim = obs_dim
        torch.manual_seed(self.cfg.seed)
        self.q1 = self._make_net(obs_dim)
        self.q2 = self._make_net(obs_dim)
        self.q1_target = self._make_net(obs_dim)
        self.q2_target = self._make_net(obs_dim)
        self.q1_target.load_state_dict(self.q1.state_dict())
        self.q2_target.load_state_dict(self.q2.state_dict())
        self.q1_target.eval()
        self.q2_target.eval()

        self._params = list(self.q1.parameters()) + list(self.q2.parameters())
        self.opt = torch.optim.AdamW(
            self._params,
            lr=self.cfg.lr,
            weight_decay=self.weight_decay,
            eps=self.adam_eps,
        )
        self.buffer = SequenceReplayBuffer(
            obs_dim,
            self.cfg.buffer_size,
            seed=self.cfg.seed,
        )
        self.rng = np.random.default_rng(self.cfg.seed)
        self.reset_context()

    def _sync_obs_dim(self, obs: np.ndarray) -> None:
        dim = int(np.asarray(obs).shape[-1])
        if dim == self.obs_dim:
            return
        if self.steps == 0 and self.updates == 0 and not self._loaded:
            self._build(dim)
        else:
            raise ValueError(f"Expected obs_dim={self.obs_dim}, got {dim}.")

    def _soft_update(self) -> None:
        with torch.no_grad():
            for p, pt in zip(self.q1.parameters(), self.q1_target.parameters()):
                pt.lerp_(p, self.tau)
            for p, pt in zip(self.q2.parameters(), self.q2_target.parameters()):
                pt.lerp_(p, self.tau)

    # --- acting ---
    @torch.no_grad()
    def q_values(self, obs: np.ndarray, update_context: bool = False) -> np.ndarray:
        self._sync_obs_dim(obs)
        obs_arr = np.asarray(obs, dtype=np.float32)
        if update_context:
            self._context.append(obs_arr)
            window = np.stack(list(self._context), axis=0)
        else:
            prefix = list(self._context)[-(self.context_len - 1) :] if self.context_len > 1 else []
            window = np.stack(prefix + [obs_arr], axis=0)

        x = torch.as_tensor(window, dtype=torch.float32, device=self.device).unsqueeze(0)  # (1, L, obs_dim)
        if self.obs_clip > 0.0:
            x = x.clamp(-self.obs_clip, self.obs_clip)

        was_training = self.q1.training
        if self.dropout > 0.0 and was_training:
            self.q1.eval()
            self.q2.eval()
        try:
            q1 = self.q1(x)[:, -1]
            q2 = self.q2(x)[:, -1]
        finally:
            if self.dropout > 0.0 and was_training:
                self.q1.train()
                self.q2.train()

        q = torch.minimum(q1, q2)
        if self.value_rescale:
            q = _inv_rescale(q, self.value_rescale_eps)
        return q.squeeze(0).cpu().numpy()

    def act(self, obs: np.ndarray, greedy: bool = False) -> int:
        eps = 0.0 if greedy else self.epsilon()
        # Always append the observation to the context window, even on exploratory actions
        q = self.q_values(obs, update_context=True)
        self.last_q = q
        if self.rng.random() < eps:
            return int(self.rng.integers(self.num_actions))
        return int(np.argmax(q))

    def observe(
        self,
        obs,
        action,
        reward,
        next_obs,
        terminated: bool,
        truncated: bool = False,
    ) -> Optional[float]:
        """Store a transition, reset context on episode end, and maybe train."""
        self._sync_obs_dim(obs)
        self.buffer.add(
            obs,
            action,
            reward,
            next_obs,
            terminated,
            truncated,
            bootstrap_on_truncation=self.bootstrap_on_truncation,
        )
        if terminated or truncated:
            self.reset_context()
        self.steps += 1
        if self.eps_boost > 0.0:
            self.eps_boost = max(0.0, self.eps_boost - self.eps_boost_decay)
        loss = None
        c = self.cfg
        min_ready = max(c.learning_starts, c.batch_size, self.context_len)
        if len(self.buffer) >= min_ready and self.steps % c.train_every == 0:
            loss = self.update()
        return loss

    def update(self) -> float:
        c = self.cfg
        obs_seq, a, r, d, mask, is_ep_start = self.buffer.sample(c.batch_size, self.context_len)
        dev = self.device
        obs_seq = torch.as_tensor(obs_seq, device=dev)          # (B, T+1, obs_dim)
        if self.obs_clip > 0.0:
            obs_seq = obs_seq.clamp(-self.obs_clip, self.obs_clip)
        a = torch.as_tensor(a, device=dev)                      # (B, T)
        r = torch.as_tensor(r, device=dev)                      # (B, T)
        d = torch.as_tensor(d, device=dev)                      # (B, T)
        mask = torch.as_tensor(mask, device=dev)                # (B, T)
        is_ep_start = torch.as_tensor(is_ep_start, device=dev)  # (B,)

        K = self.burn_in
        if 0 < K < self.context_len:
            burn_rows = (~is_ep_start).unsqueeze(1)
            mask = mask.clone()
            mask[:, :K] = torch.where(burn_rows, torch.zeros_like(mask[:, :K]), mask[:, :K])

        cur_obs = obs_seq[:, :-1]   # (B, T, obs_dim)
        next_obs = obs_seq[:, 1:]   # (B, T, obs_dim)

        q1_cur = self.q1(cur_obs)   # (B, T, A)
        q2_cur = self.q2(cur_obs)   # (B, T, A)

        a_idx = a.unsqueeze(2)
        q1_sa = q1_cur.gather(2, a_idx).squeeze(2)
        q2_sa = q2_cur.gather(2, a_idx).squeeze(2)

        with torch.no_grad():
            both_obs = torch.cat([cur_obs, next_obs], dim=0)
            q1_t_cur, q1_t_shift = self.q1_target(both_obs).chunk(2, dim=0)
            q2_t_cur, q2_t_shift = self.q2_target(both_obs).chunk(2, dim=0)

            # Steps 0..T-2 keep o_0 in context via *_cur[:, 1:]; step T-1 slides to [o_1..o_T].
            q1_t_next = torch.cat([q1_t_cur[:, 1:], q1_t_shift[:, -1:]], dim=1)
            q2_t_next = torch.cat([q2_t_cur[:, 1:], q2_t_shift[:, -1:]], dim=1)
            q_t_min = torch.minimum(q1_t_next, q2_t_next)

            if c.double_dqn:
                q1_next_tail = self.q1(next_obs)[:, -1:]
                q2_next_tail = self.q2(next_obs)[:, -1:]
                q1_online_next = torch.cat([q1_cur[:, 1:].detach(), q1_next_tail], dim=1)
                q2_online_next = torch.cat([q2_cur[:, 1:].detach(), q2_next_tail], dim=1)
                a2 = torch.minimum(q1_online_next, q2_online_next).argmax(dim=2, keepdim=True)
                q_next = q_t_min.gather(2, a2).squeeze(2)
            else:
                q_next = q_t_min.max(dim=2).values

            if self.value_rescale:
                q_next_raw = _inv_rescale(q_next, self.value_rescale_eps)
                y = _rescale(r + c.gamma * (1.0 - d) * q_next_raw, self.value_rescale_eps)
            else:
                y = r + c.gamma * (1.0 - d) * q_next

        denom = mask.sum().clamp(min=1.0)
        loss1 = (F.smooth_l1_loss(q1_sa, y, beta=self.huber_beta, reduction="none") * mask).sum() / denom
        loss2 = (F.smooth_l1_loss(q2_sa, y, beta=self.huber_beta, reduction="none") * mask).sum() / denom
        loss = 0.5 * (loss1 + loss2)

        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self._params, c.grad_clip)
        self.opt.step()

        self.updates += 1
        if self.tau > 0.0:
            self._soft_update()
        elif self.updates % self.target_update_every == 0:
            self.q1_target.load_state_dict(self.q1.state_dict())
            self.q2_target.load_state_dict(self.q2.state_dict())
        return float(loss.item())

    # --- checkpoints ---
    def save(self, path: str, extra: Optional[dict] = None, with_buffer: bool = False) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        if with_buffer:
            self.buffer.save(os.path.splitext(path)[0] + "_buffer.npz")
        tmp = path + ".tmp"
        torch.save({
            "arch": "dtqn",
            "q1": self.q1.state_dict(),
            "q2": self.q2.state_dict(),
            "q1_target": self.q1_target.state_dict(),
            "q2_target": self.q2_target.state_dict(),
            "opt": self.opt.state_dict(),
            "steps": self.steps,
            "updates": self.updates,
            "obs_dim": self.obs_dim,
            "num_actions": self.num_actions,
            "d_model": self.d_model,
            "num_heads": self.num_heads,
            "num_layers": self.num_layers,
            "ffn_dim": self.ffn_dim,
            "context_len": self.context_len,
            "gate": self.gate,
            "pos_enc": self.pos_enc,
            "value_rescale": self.value_rescale,
            "extra": extra or {},
            "rng": self.rng.bit_generator.state,
            "buffer_rng": self.buffer.rng.bit_generator.state,
            "torch_rng": torch.get_rng_state(),
        }, tmp)
        os.replace(tmp, path)

    def load(self, path: str, with_buffer: bool = False) -> dict:
        ck = torch.load(path, map_location=self.device, weights_only=False)
        if ck.get("arch") != "dtqn":
            raise ValueError(
                f"Checkpoint {path} is not a DTQN checkpoint (arch={ck.get('arch')!r}). "
                "Start a fresh run without --resume."
            )
        if bool(ck.get("value_rescale", False)) != self.value_rescale:
            raise ValueError(
                f"Checkpoint has value_rescale={ck.get('value_rescale', False)}, "
                f"but this agent has value_rescale={self.value_rescale}. Start a fresh run without --resume."
            )
        ck_spec = (
            ck["obs_dim"],
            ck["num_actions"],
            ck["d_model"],
            ck["num_heads"],
            ck["num_layers"],
            ck["ffn_dim"],
            ck["context_len"],
            ck.get("gate", "gru"),
            ck.get("pos_enc", "learned"),
        )
        cur_spec = (
            self.obs_dim,
            self.num_actions,
            self.d_model,
            self.num_heads,
            self.num_layers,
            self.ffn_dim,
            self.context_len,
            self.gate,
            self.pos_enc,
        )
        if ck_spec != cur_spec:
            raise ValueError(
                f"Checkpoint spec {ck_spec} does not match this DTQN agent {cur_spec}."
            )
        self.q1.load_state_dict(ck["q1"])
        self.q2.load_state_dict(ck["q2"])
        self.q1_target.load_state_dict(ck["q1_target"])
        self.q2_target.load_state_dict(ck["q2_target"])
        self.opt.load_state_dict(ck["opt"])
        self.steps = ck["steps"]
        self.updates = ck["updates"]
        self.reset_context()
        self._loaded = True
        if "rng" in ck:
            self.rng.bit_generator.state = ck["rng"]
            self.buffer.rng.bit_generator.state = ck["buffer_rng"]
            torch.set_rng_state(ck["torch_rng"].cpu())
        buf = os.path.splitext(path)[0] + "_buffer.npz"
        if with_buffer and os.path.exists(buf):
            self.buffer.load(buf)
        return ck.get("extra", {})