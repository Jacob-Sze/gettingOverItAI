"""Transition logging.

transitions.csv has one row per macro-action step with the RAW (unnormalized) mod frames
before and after, so the data can train a dynamics model later (model-based extension)
or be re-normalized with different scales.
episodes.csv has one row per episode, for learning curves in the report.
"""

from __future__ import annotations

import csv
import os

from .protocol import Frame

EPISODE_COLS = ["episode", "env_steps", "length", "return", "success", "died", "falls", "stalled", "best_progress", "route_length",
                "best_height", "start_height", "epsilon", "mean_loss", "wall_s", "mean_max_q", "mean_chosen_q",
                # curriculum runs only (empty otherwise)
                "stage", "n_stages", "start_index", "goal_index", "from_frontier", "stage_success_rate", "advanced"]


class RunLogger:
    def __init__(self, run_dir: str, log_transitions: bool = True):
        os.makedirs(run_dir, exist_ok=True)
        self.run_dir = run_dir
        self._tf = None
        if log_transitions:
            path = os.path.join(run_dir, "transitions.csv")
            new = not os.path.exists(path)
            self._tf = open(path, "a", newline="")
            self._tw = csv.writer(self._tf)
            if new:
                names = Frame.field_names()
                self._tw.writerow(["episode", "step"] + [f"s_{n}" for n in names] + ["action", "reward"]
                                  + [f"s2_{n}" for n in names] + ["terminated", "truncated", "frames_held"])
        path = os.path.join(run_dir, "episodes.csv")
        new = not os.path.exists(path)
        self._cols = EPISODE_COLS
        if not new:  # resuming an older run: keep its columns so rows stay aligned
            with open(path, newline="") as f:
                self._cols = next(csv.reader(f), EPISODE_COLS)
        self._ef = open(path, "a", newline="")
        self._ew = csv.writer(self._ef)
        if new:
            self._ew.writerow(EPISODE_COLS)

    def transition(self, episode: int, step: int, prev: Frame, action: int, reward: float, nxt: Frame,
                   terminated: bool, truncated: bool, frames_held: int) -> None:
        if self._tf is None:
            return
        self._tw.writerow([episode, step] + prev.as_list() + [action, f"{reward:.5f}"] + nxt.as_list()
                          + [int(terminated), int(truncated), frames_held])

    def episode(self, **row) -> None:
        self._ew.writerow([row.get(k) for k in self._cols])
        self._ef.flush()
        if self._tf is not None:
            self._tf.flush()

    def close(self) -> None:
        self._ef.close()
        if self._tf is not None:
            self._tf.close()
