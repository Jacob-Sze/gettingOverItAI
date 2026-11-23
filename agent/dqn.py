"""DQN (Mnih et al. 2015) with the Double-DQN target (van Hasselt et al. 2016).

CS 530 links:
- Q-learning target  y = r + gamma * max_a' Q(s', a')  is the Bellman optimality backup
  from value iteration, applied to sampled transitions instead of a known model.
- The network replaces the Q-table: it generalizes across a continuous state, which is
  why a few extra state features barely change learning speed (no tabular blow-up).
- Replay buffer breaks the correlation between consecutive samples; the target network
  keeps the regression target fixed for a while so the backup doesn't chase itself.
- epsilon-greedy = exploration vs exploitation.
"""

from __future__ import annotations

import os
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import DQNConfig


class QNetwork(nn.Module):
    def __init__(self, obs_dim: int, num_actions: int, hidden=(128, 128)):
        super().__init__()
        layers, last = [], obs_dim
        for h in hidden:
            layers += [nn.Linear(last, h), nn.ReLU()]
            last = h
        layers.append(nn.Linear(last, num_actions))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ReplayBuffer:
    """Fixed-size circular buffer of (s, a, r, s', done) in numpy arrays."""

    def __init__(self, obs_dim: int, capacity: int, seed: int = 0):
        self.capacity = capacity
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)  # 1 = terminal (no bootstrap)
        self.idx = 0
        self.size = 0
        self.rng = np.random.default_rng(seed)

    def add(self, obs, action, reward, next_obs, terminated: bool) -> None:
        i = self.idx
        self.obs[i] = obs
        self.actions[i] = action
        self.rewards[i] = reward
        self.next_obs[i] = next_obs
        self.dones[i] = float(terminated)
        self.idx = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int):
        ix = self.rng.integers(0, self.size, size=batch_size)
        return (self.obs[ix], self.actions[ix], self.rewards[ix], self.next_obs[ix], self.dones[ix])

    def __len__(self) -> int:
        return self.size

    def save(self, path: str) -> None:
        n = self.size
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:  # write then rename, so an interrupted save keeps the old file
            np.savez_compressed(f, obs=self.obs[:n], next_obs=self.next_obs[:n], actions=self.actions[:n],
                                rewards=self.rewards[:n], dones=self.dones[:n], idx=self.idx)
        os.replace(tmp, path)

    def load(self, path: str) -> None:
        d = np.load(path)
        n = len(d["actions"])
        self.obs[:n], self.next_obs[:n] = d["obs"], d["next_obs"]
        self.actions[:n], self.rewards[:n], self.dones[:n] = d["actions"], d["rewards"], d["dones"]
        self.size = n
        self.idx = int(d["idx"]) % self.capacity


class DQNAgent:
    def __init__(self, obs_dim: int, num_actions: int, cfg: DQNConfig, device: Optional[str] = None):
        self.cfg = cfg
        self.obs_dim = obs_dim
        self.num_actions = num_actions
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        torch.manual_seed(cfg.seed)
        self.q = QNetwork(obs_dim, num_actions, cfg.hidden).to(self.device)
        self.q_target = QNetwork(obs_dim, num_actions, cfg.hidden).to(self.device)
        self.q_target.load_state_dict(self.q.state_dict())
        self.q_target.eval()
        self.opt = torch.optim.Adam(self.q.parameters(), lr=cfg.lr)
        self.buffer = ReplayBuffer(obs_dim, cfg.buffer_size, seed=cfg.seed)
        self.rng = np.random.default_rng(cfg.seed)
        self.steps = 0  # env steps seen
        self.updates = 0

    # --- acting ---
    @torch.no_grad()
    def q_values(self, obs: np.ndarray) -> np.ndarray:
        x = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        return self.q(x).squeeze(0).cpu().numpy()

    def act(self, obs: np.ndarray, greedy: bool = False) -> int:
        eps = 0.0 if greedy else self.cfg.epsilon(self.steps)
        q = self.q_values(obs)
        self.last_q = q  # the Q-values behind this decision, for logging
        if self.rng.random() < eps:
            return int(self.rng.integers(self.num_actions))
        return int(np.argmax(q))

    # --- learning ---
    def observe(self, obs, action, reward, next_obs, terminated: bool) -> Optional[float]:
        """Store a transition, maybe train. Returns the loss if a gradient step ran."""
        self.buffer.add(obs, action, reward, next_obs, terminated)
        self.steps += 1
        loss = None
        c = self.cfg
        if len(self.buffer) >= max(c.learning_starts, c.batch_size) and self.steps % c.train_every == 0:
            loss = self.update()
        if self.steps % c.target_update_every == 0:
            self.q_target.load_state_dict(self.q.state_dict())
        return loss

    def update(self) -> float:
        c = self.cfg
        o, a, r, o2, d = self.buffer.sample(c.batch_size)
        dev = self.device
        o = torch.as_tensor(o, device=dev)
        a = torch.as_tensor(a, device=dev)
        r = torch.as_tensor(r, device=dev)
        o2 = torch.as_tensor(o2, device=dev)
        d = torch.as_tensor(d, device=dev)

        q_sa = self.q(o).gather(1, a.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            if c.double_dqn:
                # online net picks a', target net scores it (reduces max-bias overestimation)
                a2 = self.q(o2).argmax(dim=1, keepdim=True)
                q_next = self.q_target(o2).gather(1, a2).squeeze(1)
            else:
                q_next = self.q_target(o2).max(dim=1).values
            y = r + c.gamma * (1.0 - d) * q_next
        loss = F.smooth_l1_loss(q_sa, y)  # Huber: robust to the occasional huge reward
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), c.grad_clip)
        self.opt.step()
        self.updates += 1
        return float(loss.item())

    # --- checkpoints ---
    def save(self, path: str, extra: Optional[dict] = None, with_buffer: bool = False) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        if with_buffer:  # buffer first: a checkpoint never points at a newer buffer than itself
            self.buffer.save(os.path.splitext(path)[0] + "_buffer.npz")
        tmp = path + ".tmp"
        torch.save({
            "q": self.q.state_dict(),
            "q_target": self.q_target.state_dict(),
            "opt": self.opt.state_dict(),
            "steps": self.steps,
            "updates": self.updates,
            "obs_dim": self.obs_dim,
            "num_actions": self.num_actions,
            "extra": extra or {},
            "rng": self.rng.bit_generator.state,
            "buffer_rng": self.buffer.rng.bit_generator.state,
            "torch_rng": torch.get_rng_state(),
        }, tmp)
        os.replace(tmp, path)  # atomic: Ctrl+C mid-save leaves the previous checkpoint intact

    def load(self, path: str, with_buffer: bool = False) -> dict:
        ck = torch.load(path, map_location=self.device, weights_only=False)
        if ck["obs_dim"] != self.obs_dim or ck["num_actions"] != self.num_actions:
            raise ValueError(f"Checkpoint is for obs_dim={ck['obs_dim']}, actions={ck['num_actions']}; "
                             f"this agent has {self.obs_dim}, {self.num_actions}. Check --obs-mode, --action-mode "
                             f"and --num-angles: a model only fits the action set it was trained with.")
        self.q.load_state_dict(ck["q"])
        self.q_target.load_state_dict(ck["q_target"])
        self.opt.load_state_dict(ck["opt"])
        self.steps = ck["steps"]
        self.updates = ck["updates"]
        if "rng" in ck:
            self.rng.bit_generator.state = ck["rng"]
            self.buffer.rng.bit_generator.state = ck["buffer_rng"]
            torch.set_rng_state(ck["torch_rng"])
        buf = os.path.splitext(path)[0] + "_buffer.npz"
        if with_buffer and os.path.exists(buf):
            self.buffer.load(buf)
        return ck.get("extra", {})
