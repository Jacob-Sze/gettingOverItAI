"""Curriculum over an ordered list of checkpoint points (one model for the whole route).

path.txt (default; one point per line, read leniently), or points.json:
    {"points": [[x, y], ...], "goal_radius": 1.0, "goal_max_speed": null}
(goal_max_speed is optional: by default the pot only has to reach the goal circle, at any speed.)
The points are in route order, start first, final goal last; each is a rest pose, used as a start. They are the
route's waypoints for the progress reward AND the places an episode can start from.

Each episode is a (start point i, goal point j) pair. Progress is measured along the WHOLE route
(arc length from point 0), so the potential Phi = k * progress is a function of the state alone
and means the same thing whichever point the episode started at.

Curriculum (CS 530: shaping the start-state distribution so a sparse reward gets found):
  reverse (default)  goal = the final point. Stage 0 starts from the last `stage_size` points
                     (a few moves from the goal, so success is common); each time the success rate
                     passes the threshold the start pool grows backward toward point 0.
                     This is a reverse curriculum (Florensa et al. 2017).
  forward            Stage 0 is the first `stage_size` points with the goal `stage_size` points ahead;
                     each stage moves the goal further along the route, until it is the final point.
  none               every episode starts at point 0 and ends at the final point (no curriculum).
`goal_span` > 0 overrides the goal: reach the point `goal_span` ahead of the start.

Stage logic: with probability `mix` an episode is drawn from the older part of the pool (earlier
stages, to limit forgetting), otherwise from the frontier chunk (the newest stage's points).
Only frontier episodes count for advancing: when the last `window` of them succeeded at least
`threshold` of the time, the stage advances.
"""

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
MODES = ("reverse", "forward", "none")


_NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
_PAIR = re.compile(r"[\(\[]\s*(" + _NUM + r")\s*[,;\s]\s*(" + _NUM + r")\s*[\)\]]")
_LABEL = re.compile(r"^\s*[A-Za-z_]*\s*\d+\s*[:.)\]=-]\s+")  # "12:", "p3)", "7. " before the numbers


def _parse_line(line: str):
    """Points on one line of a text file: [] for a blank or comment line, None for a text line with
    no numbers (a header), else [(x, y), ...]."""
    line = line.replace("\u2212", "-").replace("\u2013", "-")  # unicode minus / en dash
    line = re.split(r"#|//", line, maxsplit=1)[0].strip()
    if not line:
        return []
    if not re.search(r"\d", line):
        return None  # a header like "x, y"
    pairs = _PAIR.findall(line)
    if len(pairs) >= 1 and not re.sub(_PAIR, "", line).strip(" ,;\t"):
        return [(float(a), float(b)) for a, b in pairs]  # "(x, y)" or "(x, y) (x, y)" or "[x, y]"
    nums = re.findall(_NUM, line)
    if len(nums) > 2:
        nums = re.findall(_NUM, _LABEL.sub("", line, count=1))  # drop an index label like "12:"
    if len(nums) != 2:
        raise ValueError(f"expected two numbers (x and y) but found {len(nums)}")
    return [(float(nums[0]), float(nums[1]))]


def parse_points_text(text: str, name: str = "points") -> List[Point]:
    """Lenient parser for a text file of points, one per line. Accepts `x, y`, `x y`, `x;y`, tab
    separated, `(x, y)`, `[x, y]`, `x=1.5 y=2`, trailing commas, `#` or `//` comments, blank lines,
    one header line, and also a whole JSON list like [[x, y], ...]."""
    text = text.lstrip("\ufeff")
    t = text.strip()
    if t[:1] in "[{" and t:
        try:
            data = json.loads(t)
            if isinstance(data, dict):
                data = data["points"]
            return [(float(p[0]), float(p[1])) for p in data]
        except (ValueError, KeyError, TypeError, IndexError):
            pass  # not JSON after all (e.g. one "[x, y]" per line): read it line by line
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
    """(points, options). .json: {"points": [...], ...} or a bare list. Anything else (path.txt,
    .csv): one point per line, read leniently (see parse_points_text)."""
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
    mode: str = "reverse"
    stage_size: int = 5  # points added per stage
    threshold: float = 0.7  # frontier success rate needed to advance
    window: int = 20  # ... measured over this many frontier episodes
    mix: float = 0.2  # share of episodes drawn from the older part of the pool
    goal_span: int = 0  # 0 = default goal for the mode; N = the point N ahead of the start
    goal_radius: float = 1.0
    goal_max_speed: Optional[float] = None  # None = reaching the circle is enough, at any speed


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
        self.history: deque = deque(maxlen=cfg.window)  # frontier outcomes in the current stage
        self.stage_eps = [0] * self.n_stages  # frontier episodes / successes per stage, ever
        self.stage_succ = [0] * self.n_stages
        self.last_rate: Optional[float] = None

    # --- pools ---
    def pool(self, stage: Optional[int] = None) -> Tuple[List[int], List[int], int]:
        """(all start indices unlocked, frontier chunk of them, default goal index) for a stage."""
        s = self.stage if stage is None else stage
        size, last = self.cfg.stage_size, self.last
        if self.cfg.mode == "none":
            return [0], [0], last
        if self.cfg.mode == "reverse":
            lo = max(0, last - size * (s + 1))
            hi = last - size * s  # exclusive end of the frontier chunk
            return list(range(lo, last)), list(range(lo, hi)), last
        g = min(last, size * (s + 1))  # forward: the goal moves out
        return list(range(0, g)), list(range(max(0, g - size), g)), g

    def goal_for(self, start: int, stage_goal: int) -> int:
        if self.cfg.goal_span > 0:
            return min(self.last, start + self.cfg.goal_span)
        return stage_goal

    # --- sampling and sections ---
    def sample(self) -> Tuple[Section, dict]:
        pool, frontier, stage_goal = self.pool()
        older = [i for i in pool if i not in set(frontier)]
        from_frontier = not (older and self.rng.random() < self.cfg.mix)
        start = int(self.rng.choice(frontier if from_frontier else older))
        goal = self.goal_for(start, stage_goal)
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
            start_slot="",  # always resetat the point's coordinates
            progress_offset=self.cum[start])

    def full_section(self) -> Section:
        """The whole route, point 0 to the final point: for evaluation and for the position scaling."""
        return self.section(0, self.last)

    # --- outcomes ---
    def record(self, success: bool, from_frontier: bool = True) -> bool:
        """Report an episode. Returns True if the stage just advanced."""
        if not from_frontier:
            return False
        self.stage_eps[self.stage] += 1
        self.stage_succ[self.stage] += int(success)
        self.history.append(int(success))
        self.last_rate = self.rate()  # before a possible advance clears the window
        if (self.stage < self.n_stages - 1 and len(self.history) >= self.cfg.window
                and self.rate() >= self.cfg.threshold):
            self.stage += 1
            self.history.clear()
            return True
        return False

    def rate(self) -> Optional[float]:
        """Success rate over the last `window` frontier episodes of this stage (None before any)."""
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

    # --- checkpoint ---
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
