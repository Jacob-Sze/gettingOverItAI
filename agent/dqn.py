"""Clipped Double-DRQN with R2D2 Stabilization (Hausknecht & Stone 2015; Fujimoto et al. 2018; Kapturowski et al. 2019).

CS 530 links:
- Twin recurrent networks Q_1(o_t, h_{t-1}, a) and Q_2(o_t, h_{t-1}, a) handle partial
  observability (POMDPs) while curbing max-bias overestimation via min(Q_1', Q_2').
- LayerNorm after each encoder layer and after the GRU, orthogonal recurrent init, and
  stored rollout hidden states with detached burn-in prevent hidden-state drift across
  rollouts longer than seq_len.
- Invertible value rescaling h(x) = sign(x)(sqrt(|x| + 1) - 1) + eps * x compresses TD
  targets without distorting argmax action selection.
- Hard target updates keyed on gradient updates (rather than fast Polyak tracking) break
  the moving-target bootstrapping feedback loop.
"""

from __future__ import annotations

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


class RecurrentQNetwork(nn.Module):
    """MLP encoder (with LayerNorm) -> GRU -> LayerNorm -> linear Q-head.

    Expects (B, T, obs_dim) and returns (q_values, next_hidden) with shapes
    (B, T, num_actions) and (rnn_layers, B, rnn_hidden).
    """

    def __init__(
        self,
        obs_dim: int,
        num_actions: int,
        hidden: tuple[int, ...] = (128,),
        rnn_hidden: int = 128,
        rnn_layers: int = 1,
    ):
        super().__init__()
        layers, last = [], obs_dim
        for h in hidden:
            layers += [nn.Linear(last, h), nn.LayerNorm(h), nn.ReLU()]
            last = h
        self.encoder = nn.Sequential(*layers) if layers else nn.Identity()
        self.rnn = nn.GRU(last, rnn_hidden, num_layers=rnn_layers, batch_first=True)
        for name, param in self.rnn.named_parameters():
            if "weight_hh" in name:
                nn.init.orthogonal_(param)
        self.rnn_norm = nn.LayerNorm(rnn_hidden)
        self.head = nn.Linear(rnn_hidden, num_actions)

    def forward(
        self, x: torch.Tensor, hidden: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        squeeze_time = x.ndim == 2
        if squeeze_time:
            x = x.unsqueeze(1)
        z = self.encoder(x)
        out, next_hidden = self.rnn(z, hidden)
        q = self.head(self.rnn_norm(out))
        if squeeze_time:
            q = q.squeeze(1)
        return q, next_hidden


class SequenceReplayBuffer:
    """Fixed-size circular buffer that samples contiguous chunks with stored hidden states."""

    def __init__(
        self,
        obs_dim: int,
        capacity: int,
        rnn_layers: int = 1,
        rnn_hidden: int = 128,
        seed: int = 0,
    ):
        self.capacity = capacity
        self.rnn_layers = rnn_layers
        self.rnn_hidden = rnn_hidden
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)    # 1 = no bootstrap
        self.ep_ends = np.zeros(capacity, dtype=np.float32)  # 1 = terminated OR truncated
        self.h1 = np.zeros((capacity, rnn_layers, rnn_hidden), dtype=np.float32)
        self.h2 = np.zeros((capacity, rnn_layers, rnn_hidden), dtype=np.float32)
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
        h1: Optional[torch.Tensor] = None,
        h2: Optional[torch.Tensor] = None,
        bootstrap_on_truncation: bool = False,
    ) -> None:
        i = self.idx
        self.obs[i] = obs
        self.actions[i] = action
        self.rewards[i] = reward
        self.next_obs[i] = next_obs
        self.dones[i] = float(terminated if bootstrap_on_truncation else (terminated or truncated))
        self.ep_ends[i] = float(terminated or truncated)
        if h1 is None:
            self.h1[i].fill(0.0)
        else:
            self.h1[i] = h1.squeeze(1).detach().cpu().numpy()
        if h2 is None:
            self.h2[i].fill(0.0)
        else:
            self.h2[i] = h2.squeeze(1).detach().cpu().numpy()
        self.idx = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, seq_len: int):
        """Return (obs_seq, actions, rewards, dones, mask, h1_init, h2_init, is_ep_start).

        obs_seq has shape (B, T+1, obs_dim) so one RNN pass produces aligned Q(o_t)
        and Q(o'_t) without resetting the hidden state between o_t and o'_t.
        """
        oldest = self.idx if self.size == self.capacity else 0
        max_start = self.size - seq_len + 1
        starts = self.rng.integers(0, max_start, size=batch_size)
        ix = (oldest + starts[:, None] + np.arange(seq_len)[None, :]) % self.capacity

        o = self.obs[ix]           # (B, T, obs_dim)
        a = self.actions[ix]       # (B, T)
        r = self.rewards[ix]       # (B, T)
        o2 = self.next_obs[ix]     # (B, T, obs_dim)
        d = self.dones[ix]         # (B, T)
        ep_ends = self.ep_ends[ix] # (B, T)

        mask = np.ones((batch_size, seq_len), dtype=np.float32)
        if seq_len > 1:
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

        h1_init = np.ascontiguousarray(np.swapaxes(self.h1[start_ix], 0, 1))
        h2_init = np.ascontiguousarray(np.swapaxes(self.h2[start_ix], 0, 1))
        if np.any(is_ep_start):
            h1_init[:, is_ep_start] = 0.0
            h2_init[:, is_ep_start] = 0.0

        return obs_seq, a, r, d, mask, h1_init, h2_init, is_ep_start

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
                h1=self.h1[:n],
                h2=self.h2[:n],
                idx=self.idx,
            )
        os.replace(tmp, path)

    def load(self, path: str) -> None:
        d = np.load(path)
        n = len(d["actions"])
        self.obs[:n], self.next_obs[:n] = d["obs"], d["next_obs"]
        self.actions[:n], self.rewards[:n], self.dones[:n] = d["actions"], d["rewards"], d["dones"]
        self.ep_ends[:n] = d["ep_ends"] if "ep_ends" in d else d["dones"]
        if "h1" in d and "h2" in d and d["h1"].shape[1:] == (self.rnn_layers, self.rnn_hidden):
            self.h1[:n], self.h2[:n] = d["h1"], d["h2"]
        else:
            self.h1[:n].fill(0.0)
            self.h2[:n].fill(0.0)
        self.size = n
        self.idx = int(d["idx"]) % self.capacity


class DRQNAgent:
    def __init__(self, obs_dim: int, num_actions: int, cfg: DQNConfig, device: Optional[str] = None):
        self.cfg = cfg
        self.num_actions = num_actions
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.rnn_hidden = int(getattr(cfg, "rnn_hidden", 128))
        self.rnn_layers = int(getattr(cfg, "rnn_layers", 1))
        self.seq_len = int(getattr(cfg, "seq_len", 16))
        self.burn_in = int(getattr(cfg, "burn_in", 4))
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
        self.hidden1: Optional[torch.Tensor] = None
        self.hidden2: Optional[torch.Tensor] = None
        self._prev_hidden1: Optional[torch.Tensor] = None
        self._prev_hidden2: Optional[torch.Tensor] = None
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

    def reset_hidden(self) -> None:
        """Reset recurrent hidden states at the start of every episode."""
        self.hidden1 = None
        self.hidden2 = None
        self._prev_hidden1 = None
        self._prev_hidden2 = None

    def _build(self, obs_dim: int) -> None:
        self.obs_dim = obs_dim
        torch.manual_seed(self.cfg.seed)
        self.q1 = RecurrentQNetwork(
            obs_dim, self.num_actions, self.cfg.hidden, self.rnn_hidden, self.rnn_layers
        ).to(self.device)
        self.q2 = RecurrentQNetwork(
            obs_dim, self.num_actions, self.cfg.hidden, self.rnn_hidden, self.rnn_layers
        ).to(self.device)
        self.q1_target = RecurrentQNetwork(
            obs_dim, self.num_actions, self.cfg.hidden, self.rnn_hidden, self.rnn_layers
        ).to(self.device)
        self.q2_target = RecurrentQNetwork(
            obs_dim, self.num_actions, self.cfg.hidden, self.rnn_hidden, self.rnn_layers
        ).to(self.device)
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
            rnn_layers=self.rnn_layers,
            rnn_hidden=self.rnn_hidden,
            seed=self.cfg.seed,
        )
        self.rng = np.random.default_rng(self.cfg.seed)
        self.reset_hidden()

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
    def q_values(self, obs: np.ndarray, update_hidden: bool = False) -> np.ndarray:
        self._sync_obs_dim(obs)
        x = torch.as_tensor(obs, dtype=torch.float32, device=self.device).view(1, 1, -1)
        if self.obs_clip > 0.0:
            x = x.clamp(-self.obs_clip, self.obs_clip)
        if update_hidden:
            self._prev_hidden1 = self.hidden1
            self._prev_hidden2 = self.hidden2
        q1, h1 = self.q1(x, self.hidden1)
        q2, h2 = self.q2(x, self.hidden2)
        if update_hidden:
            self.hidden1 = h1
            self.hidden2 = h2
        q = torch.minimum(q1, q2)
        if self.value_rescale:
            q = _inv_rescale(q, self.value_rescale_eps)
        return q.squeeze(0).squeeze(0).cpu().numpy()

    def act(self, obs: np.ndarray, greedy: bool = False) -> int:
        eps = 0.0 if greedy else self.epsilon()
        # Always advance both hidden states, even when taking an exploratory random action
        q = self.q_values(obs, update_hidden=True)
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
        """Store a transition, reset RNN states on episode end, and maybe train."""
        self._sync_obs_dim(obs)
        self.buffer.add(
            obs,
            action,
            reward,
            next_obs,
            terminated,
            truncated,
            h1=self._prev_hidden1,
            h2=self._prev_hidden2,
            bootstrap_on_truncation=self.bootstrap_on_truncation,
        )
        if terminated or truncated:
            self.reset_hidden()
        self.steps += 1
        if self.eps_boost > 0.0:
            self.eps_boost = max(0.0, self.eps_boost - self.eps_boost_decay)
        loss = None
        c = self.cfg
        min_ready = max(c.learning_starts, c.batch_size, self.seq_len)
        if len(self.buffer) >= min_ready and self.steps % c.train_every == 0:
            loss = self.update()
        return loss

    def update(self) -> float:
        c = self.cfg
        obs_seq, a, r, d, mask, h1_init, h2_init, is_ep_start = self.buffer.sample(
            c.batch_size, self.seq_len
        )
        dev = self.device
        obs_seq = torch.as_tensor(obs_seq, device=dev)          # (B, T+1, obs_dim)
        if self.obs_clip > 0.0:
            obs_seq = obs_seq.clamp(-self.obs_clip, self.obs_clip)
        a = torch.as_tensor(a, device=dev)                      # (B, T)
        r = torch.as_tensor(r, device=dev)                      # (B, T)
        d = torch.as_tensor(d, device=dev)                      # (B, T)
        mask = torch.as_tensor(mask, device=dev)                # (B, T)
        h1_init = torch.as_tensor(h1_init, device=dev)          # (L, B, H)
        h2_init = torch.as_tensor(h2_init, device=dev)          # (L, B, H)
        is_ep_start = torch.as_tensor(is_ep_start, device=dev)  # (B,)

        K = self.burn_in
        if 0 < K < self.seq_len:
            # Skip loss on burn-in steps for mid-episode chunks, but keep steps 0..K-1 on episode starts
            burn_rows = (~is_ep_start).unsqueeze(1)
            mask = mask.clone()
            mask[:, :K] = torch.where(burn_rows, torch.zeros_like(mask[:, :K]), mask[:, :K])

            # Detach hidden states crossing out of burn-in on mid-episode chunks
            q1_burn, h1_b = self.q1(obs_seq[:, :K], h1_init)
            q2_burn, h2_b = self.q2(obs_seq[:, :K], h2_init)
            keep_grad = is_ep_start.view(1, -1, 1)
            h1_mid = torch.where(keep_grad, h1_b, h1_b.detach())
            h2_mid = torch.where(keep_grad, h2_b, h2_b.detach())
            q1_learn, _ = self.q1(obs_seq[:, K:], h1_mid)
            q2_learn, _ = self.q2(obs_seq[:, K:], h2_mid)
            q1_all = torch.cat([q1_burn, q1_learn], dim=1)
            q2_all = torch.cat([q2_burn, q2_learn], dim=1)
        else:
            q1_all, _ = self.q1(obs_seq, h1_init)
            q2_all, _ = self.q2(obs_seq, h2_init)

        a_idx = a.unsqueeze(2)
        q1_sa = q1_all[:, :-1].gather(2, a_idx).squeeze(2)
        q2_sa = q2_all[:, :-1].gather(2, a_idx).squeeze(2)

        with torch.no_grad():
            q1_t_all, _ = self.q1_target(obs_seq, h1_init)
            q2_t_all, _ = self.q2_target(obs_seq, h2_init)
            q_t_min = torch.minimum(q1_t_all[:, 1:], q2_t_all[:, 1:])
            if c.double_dqn:
                a2 = torch.minimum(q1_all[:, 1:], q2_all[:, 1:]).detach().argmax(dim=2, keepdim=True)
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
            "q1": self.q1.state_dict(),
            "q2": self.q2.state_dict(),
            "q1_target": self.q1_target.state_dict(),
            "q2_target": self.q2_target.state_dict(),
            "opt": self.opt.state_dict(),
            "steps": self.steps,
            "updates": self.updates,
            "obs_dim": self.obs_dim,
            "num_actions": self.num_actions,
            "rnn_hidden": self.rnn_hidden,
            "rnn_layers": self.rnn_layers,
            "value_rescale": self.value_rescale,
            "extra": extra or {},
            "rng": self.rng.bit_generator.state,
            "buffer_rng": self.buffer.rng.bit_generator.state,
            "torch_rng": torch.get_rng_state(),
        }, tmp)
        os.replace(tmp, path)

    def load(self, path: str, with_buffer: bool = False) -> dict:
        ck = torch.load(path, map_location=self.device, weights_only=False)
        if "q1" not in ck or "q2" not in ck:
            raise ValueError(
                f"Checkpoint {path} uses the older single-Q DRQN format and is incompatible with Twin-Q DRQN. "
                "Start a fresh run without --resume."
            )
        if bool(ck.get("value_rescale", False)) != self.value_rescale:
            raise ValueError(
                f"Checkpoint has value_rescale={ck.get('value_rescale', False)}, "
                f"but this agent has value_rescale={self.value_rescale}. Start a fresh run without --resume."
            )
        if (
            ck["obs_dim"] != self.obs_dim
            or ck["num_actions"] != self.num_actions
            or ck.get("rnn_hidden", self.rnn_hidden) != self.rnn_hidden
            or ck.get("rnn_layers", self.rnn_layers) != self.rnn_layers
        ):
            raise ValueError(
                f"Checkpoint is for obs_dim={ck['obs_dim']}, actions={ck['num_actions']}, "
                f"rnn=({ck.get('rnn_layers')}, {ck.get('rnn_hidden')}); this agent has "
                f"{self.obs_dim}, {self.num_actions}, ({self.rnn_layers}, {self.rnn_hidden})."
            )
        self.q1.load_state_dict(ck["q1"])
        self.q2.load_state_dict(ck["q2"])
        self.q1_target.load_state_dict(ck["q1_target"])
        self.q2_target.load_state_dict(ck["q2_target"])
        self.opt.load_state_dict(ck["opt"])
        self.steps = ck["steps"]
        self.updates = ck["updates"]
        self.reset_hidden()
        self._loaded = True
        if "rng" in ck:
            self.rng.bit_generator.state = ck["rng"]
            self.buffer.rng.bit_generator.state = ck["buffer_rng"]
            torch.set_rng_state(ck["torch_rng"].cpu())
        buf = os.path.splitext(path)[0] + "_buffer.npz"
        if with_buffer and os.path.exists(buf):
            self.buffer.load(buf)
        return ck.get("extra", {})