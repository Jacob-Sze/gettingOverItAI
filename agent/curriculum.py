from __future__ import annotations

import json
import math
import os
import re
from collections import deque
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from .sections import Goal, Section

Point = Tuple[float, float]
MODES = ("none", "forward")


_NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
_PAIR = re.compile(r"[\(\[]\s*(" + _NUM + r")\s*[,;\s]\s*(" + _NUM + r")\s*[\)\]]")
_LABEL = re.compile(r"^\s*[A-Za-z_]*\s*\d+\s*[:.)\]=-]\s+")


def _parse_line(line: str):
    line = line.replace("\u2212", "-").replace("\u2013", "-")
    line = re.split(r"#|//", line, maxsplit=1)[0].strip()
    if not line:
        return []
    if not re.search(r"\d", line):
        return None
    pairs = _PAIR.findall(line)
    if len(pairs) >= 1 and not re.sub(_PAIR, "", line).strip(" ,;\t"):
        return [(float(a), float(b)) for a, b in pairs]
    nums = re.findall(_NUM, line)
    if len(nums) > 2:
        nums = re.findall(_NUM, _LABEL.sub("", line, count=1))
    if len(nums) != 2:
        raise ValueError(f"expected two numbers (x and y) but found {len(nums)}")
    return [(float(nums[0]), float(nums[1]))]


def parse_points_text(text: str, name: str = "points") -> List[Point]:
    text = text.lstrip("\ufeff")
    t = text.strip()
    if t[:1] in "[{" and t:
        try:
            data = json.loads(t)
            if isinstance(data, dict):
                data = data["points"]
            return [(float(p[0]), float(p[1])) for p in data]
        except (ValueError, KeyError, TypeError, IndexError):
            pass
    pts: List[Point] = []
    for no, raw in enumerate(text.splitlines(), 1):
        try:
            got = _parse_line(raw)
            if got is None:
                if pts:
                    raise ValueError("no numbers on this line (only a header is allowed, and only before the first point)")
                continue
            pts.extend(got)
        except ValueError as e:
            raise ValueError(f"{name} line {no}: {e}: {raw.strip()!r}") from None
    return pts


def load_points(path: str) -> Tuple[List[Point], dict]:
    opts: dict = {}
    if path.lower().endswith(".json"):
        with open(path, encoding="utf-8-sig") as f:
            data = json.load(f)
        if isinstance(data, dict):
            opts = {k: v for k, v in data.items() if k != "points"}
            data = data["points"]
        pts = [(float(p[0]), float(p[1])) for p in data]
    else:
        with open(path, encoding="utf-8-sig") as f:
            pts = parse_points_text(f.read(), os.path.basename(path))
    dedup = [p for i, p in enumerate(pts) if i == 0 or math.dist(p, pts[i - 1]) > 1e-9]
    if len(dedup) < len(pts):
        print(f"[curriculum] {path}: dropped {len(pts) - len(dedup)} point(s) repeated from the line before", flush=True)
    if len(dedup) < 2:
        raise ValueError(f"{path}: need at least 2 different points (start and final goal), found {len(dedup)}")
    return dedup, opts


def describe_points(pts: List[Point], k: int = 3) -> str:
    fmt = lambda p: f"({p[0]:.2f}, {p[1]:.2f})"
    if len(pts) <= 2 * k:
        shown = ", ".join(fmt(p) for p in pts)
    else:
        shown = ", ".join(fmt(p) for p in pts[:k]) + ", ..., " + ", ".join(fmt(p) for p in pts[-k:])
    return f"{len(pts)} points: {shown}"


@dataclass
class CurriculumConfig:
    mode: str = "none"
    stage_size: int = 5
    threshold: float = 0.7
    window: int = 20
    mix: float = 0.2
    goal_radius: float = 2.0
    goal_max_speed: Optional[float] = None


class Curriculum:
    def __init__(self, points: List[Point], cfg: Optional[CurriculumConfig] = None, seed: int = 0):
        cfg = cfg or CurriculumConfig()
        if cfg.mode not in MODES:
            raise ValueError(f"curriculum mode must be one of {MODES}")
        if cfg.stage_size < 1 or cfg.window < 1 or not 0 <= cfg.mix < 1:
            raise ValueError("stage_size and window must be >= 1, mix in [0, 1)")
        self.cfg = cfg
        self.points = [tuple(map(float, p)) for p in points]
        self.n = len(self.points)
        self.last = self.n - 1
        self.cum = [0.0]
        for a, b in zip(self.points, self.points[1:]):
            self.cum.append(self.cum[-1] + math.dist(a, b))
        self.total_length = self.cum[-1]
        self.rng = np.random.default_rng(seed)
        if cfg.mode == "none":
            self.n_stages = 1
        else:
            self.n_stages = max(1, math.ceil(self.last / cfg.stage_size))
        self.stage = 0
        self.history: deque = deque(maxlen=cfg.window)
        self.stage_eps = [0] * self.n_stages
        self.stage_succ = [0] * self.n_stages
        self.last_rate: Optional[float] = None

    def pool(self, stage: Optional[int] = None) -> Tuple[List[int], List[int], int]:
        s = self.stage if stage is None else stage
        size, last = self.cfg.stage_size, self.last
        if self.cfg.mode == "none":
            return [0], [0], last
        g = min(last, size * (s + 1))
        return list(range(0, g)), list(range(max(0, g - size), g)), g

    def sample(self) -> Tuple[Section, dict]:
        pool, frontier, stage_goal = self.pool()
        older = [i for i in pool if i not in set(frontier)]
        from_frontier = not (older and self.rng.random() < self.cfg.mix)
        start = int(self.rng.choice(frontier if from_frontier else older))
        goal = stage_goal
        meta = {"stage": self.stage, "n_stages": self.n_stages, "start_index": start, "goal_index": goal,
                "from_frontier": int(from_frontier)}
        return self.section(start, goal), meta

    def section(self, start: int, goal: int) -> Section:
        if not 0 <= start < goal <= self.last:
            raise ValueError(f"need 0 <= start < goal <= {self.last}, got {start}, {goal}")
        return Section(
            name=f"p{start}_to_p{goal}", start_pos=self.points[start],
            waypoints=self.points[start + 1:goal],
            goal=Goal(center=self.points[goal], radius=self.cfg.goal_radius, max_speed=self.cfg.goal_max_speed),
            start_slot="",
            progress_offset=self.cum[start])

    def full_section(self) -> Section:
        return self.section(0, self.last)

    def record(self, success: bool, from_frontier: bool = True) -> bool:
        if not from_frontier:
            return False
        self.stage_eps[self.stage] += 1
        self.stage_succ[self.stage] += int(success)
        self.history.append(int(success))
        self.last_rate = self.rate()
        if (self.stage < self.n_stages - 1 and len(self.history) >= self.cfg.window
                and self.rate() >= self.cfg.threshold):
            self.stage += 1
            self.history.clear()
            return True
        return False

    def rate(self) -> Optional[float]:
        return sum(self.history) / len(self.history) if self.history else None

    def stage_rate(self, stage: int) -> Optional[float]:
        return self.stage_succ[stage] / self.stage_eps[stage] if self.stage_eps[stage] else None

    @property
    def done(self) -> bool:
        return self.stage == self.n_stages - 1 and len(self.history) >= self.cfg.window and self.rate() >= self.cfg.threshold

    def describe(self) -> str:
        pool, frontier, goal = self.pool()
        r = self.rate()
        return (f"stage {self.stage + 1}/{self.n_stages} ({self.cfg.mode}): starts {pool[0]}..{pool[-1]} "
                f"(frontier {frontier[0]}..{frontier[-1]}), goal point {goal}, "
                f"success {'-' if r is None else f'{r:.0%}'} over {len(self.history)} episodes")

    def state_dict(self) -> dict:
        return {"stage": self.stage, "history": list(self.history), "stage_eps": list(self.stage_eps),
                "stage_succ": list(self.stage_succ), "rng": self.rng.bit_generator.state,
                "mode": self.cfg.mode, "n_points": self.n, "stage_size": self.cfg.stage_size}

    def load_state_dict(self, d: dict) -> None:
        if (d["mode"], d["n_points"], d["stage_size"]) != (self.cfg.mode, self.n, self.cfg.stage_size):
            raise ValueError(
                f"Checkpoint was trained with curriculum {d['mode']}, {d['n_points']} points, stage size "
                f"{d['stage_size']}; this run has {self.cfg.mode}, {self.n}, {self.cfg.stage_size}. "
                f"Use the same points file and --curriculum/--stage-size, or start a new run.")
        self.stage = int(d["stage"])
        self.history = deque(d["history"], maxlen=self.cfg.window)
        self.stage_eps, self.stage_succ = list(d["stage_eps"]), list(d["stage_succ"])
        self.rng.bit_generator.state = d["rng"]