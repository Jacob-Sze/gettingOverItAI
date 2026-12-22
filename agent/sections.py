"""Sections: one training task per stretch between two checkpoints.

A section is
    start      a pot pose at rest, saved in the mod as a slot (also on disk)
    waypoints  hand-placed points along the route from start to goal
    goal       the next checkpoint: a circle the pot must reach (optionally also with speed below max_speed)

Progress is arc length along the polyline start -> waypoints -> goal, so the reward follows
the route (over a ledge, around an overhang) instead of straight-line distance, which would
pull the pot into walls on routes that double back.

sections.json:
    {"sections": [
      {"name": "s01_tree",
       "start_slot": "s01_tree",          # optional, defaults to name
       "start_pos": [x, y],               # pot position when the start was saved
       "waypoints": [[x, y], ...],
       "goal": {"center": [x, y], "radius": 0.7}}      # optional "max_speed": 0.5 also requires a slow pot
    ]}

A section with no waypoints is a straight line from start to goal. That is a weak guide on
any route that isn't straight (most of them): add waypoints where the route bends.

Starts: by default each episode teleports the pot to start_pos with the mod's resetat command
(template pose, upright, nudged clear of terrain), so nothing has to be recorded. save-start
is an optional override that snapshots an exact pose (for example a tricky lean on a ledge).

In the game (pot at the spot; fly there with F3 if needed):
    python -m agent.sections save-template --io-dir "<game>/agent_io"              # optional: pose resetat copies
    python -m agent.sections save-start   --name s01 --io-dir "<game>/agent_io"   # optional: exact start snapshot
    python -m agent.sections add-waypoint --name s01 --io-dir "<game>/agent_io"   # adds the live pot position
    python -m agent.sections add-waypoint --name s01 --at -30.5 1.2              # or type coordinates
    python -m agent.sections remove-waypoint --name s01 --number 2               # or --all
A new waypoint is inserted where it lengthens the route least, so you can add them in any
order. For a route that doubles back on itself, record in order with --append instead.
    python -m agent.sections record       --name s01 --io-dir "<game>/agent_io"   # all of it, interactively
    python -m agent.sections import-txt   path1.txt path2.txt path3.txt           # convert .txt paths to sections.json
    python -m agent.sections show
"""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import List, Optional, Sequence, Tuple

Point = Tuple[float, float]


@dataclass
class Goal:
    center: Point
    radius: float = 0.7
    max_speed: Optional[float] = None  # world units/s; None (default) = touching the circle is enough, speed doesn't matter


@dataclass
class Section:
    name: str
    start_pos: Point
    goal: Goal
    waypoints: List[Point] = field(default_factory=list)
    start_slot: Optional[str] = None
    death_below_start: Optional[float] = None  # per-section override of EnvConfig.death_below_start
    death_behind_start: Optional[float] = None  # per-section override of EnvConfig.death_behind_start
    progress_offset: float = 0.0  # arc length of the start along a longer route (curriculum episodes)

    def __post_init__(self):
        if self.start_slot is None:
            self.start_slot = self.name
        if isinstance(self.goal, dict):
            self.goal = Goal(**self.goal)
        self.start_pos = tuple(self.start_pos)
        self.waypoints = [tuple(p) for p in self.waypoints]
        self.route = Polyline([self.start_pos] + self.waypoints + [tuple(self.goal.center)])

    def in_goal(self, x: float, y: float, vx: float, vy: float) -> bool:
        gx, gy = self.goal.center
        if math.hypot(x - gx, y - gy) > self.goal.radius:
            return False
        return self.goal.max_speed is None or math.hypot(vx, vy) <= self.goal.max_speed

    def bounds(self, margin: float = 1.0) -> Tuple[Point, Point]:
        """(center, half-extent) of the route's bounding box, for normalizing positions."""
        xs = [p[0] for p in self.route.points]
        ys = [p[1] for p in self.route.points]
        c = ((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2)
        h = (max(1.0, (max(xs) - min(xs)) / 2 + margin), max(1.0, (max(ys) - min(ys)) / 2 + margin))
        return c, h

    def to_json(self) -> dict:
        d = {"name": self.name, "start_slot": self.start_slot, "start_pos": list(self.start_pos),
             "waypoints": [list(p) for p in self.waypoints],
             "goal": {k: v for k, v in asdict(self.goal).items() if v is not None}}
        if self.progress_offset:
            d["progress_offset"] = self.progress_offset
        for k in ("death_below_start", "death_behind_start"):
            if getattr(self, k) is not None:
                d[k] = getattr(self, k)
        return d


class Polyline:
    def __init__(self, points: Sequence[Point]):
        pts = [tuple(map(float, p)) for p in points]
        # drop repeated points (e.g. a waypoint placed on the start)
        self.points = [pts[0]] + [p for a, p in zip(pts, pts[1:]) if math.dist(a, p) > 1e-9]
        if len(self.points) < 2:
            raise ValueError("a route needs a start and a goal that differ")
        self.seg_len = [math.dist(a, b) for a, b in zip(self.points, self.points[1:])]
        self.cum = [0.0]
        for L in self.seg_len:
            self.cum.append(self.cum[-1] + L)
        self.length = self.cum[-1]

    def _project_seg(self, i: int, p: Point) -> Tuple[float, float]:
        (ax, ay), (bx, by) = self.points[i], self.points[i + 1]
        dx, dy = bx - ax, by - ay
        t = ((p[0] - ax) * dx + (p[1] - ay) * dy) / (dx * dx + dy * dy)
        t = min(1.0, max(0.0, t))
        qx, qy = ax + t * dx, ay + t * dy
        return self.cum[i] + t * self.seg_len[i], math.hypot(p[0] - qx, p[1] - qy)

    def project(self, p: Point, hint: Optional[int] = None, window: int = 1) -> Tuple[float, int, float]:
        """Arc length of the closest route point, its segment, and the distance to the route.

        With a hint (the segment the pot was on last step), only nearby segments are searched.
        That stops a launch past a route that doubles back from snapping to a far-away segment.
        """
        n = len(self.seg_len)
        idx = range(n) if hint is None else range(max(0, hint - window), min(n, hint + window + 1))
        best = None
        for i in idx:
            s, d = self._project_seg(i, p)
            if best is None or d < best[2] - 1e-12:
                best = (s, i, d)
        return best


def load_sections(path: str) -> List[Section]:
    with open(path) as f:
        data = json.load(f)
    return [Section(**s) for s in data["sections"]]


def get_section(path: str, name: str) -> Section:
    secs = load_sections(path)
    for s in secs:
        if s.name == name:
            return s
    raise KeyError(f"No section '{name}' in {path}. Have: {[s.name for s in secs]}")


def save_sections(path: str, sections: List[Section]) -> None:
    with open(path, "w") as f:
        json.dump({"sections": [s.to_json() for s in sections]}, f, indent=2)


def load_txt_points(txt_path: str) -> List[Point]:
    pts: List[Point] = []
    with open(txt_path) as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            parts = line.replace(",", " ").split()
            if len(parts) < 2:
                raise ValueError(f"Expected 'x, y' on line in {txt_path}: {line!r}")
            pts.append((round(float(parts[0]), 3), round(float(parts[1]), 3)))
    if len(pts) < 2:
        raise ValueError(f"{txt_path} needs at least 2 points (start and goal)")
    return pts


def import_txt(
    sections_path: str,
    txt_paths: Sequence[str],
    goal_radius: float = 1.0,
    max_speed: Optional[float] = None,
) -> None:
    """Convert one or more path .txt files into sections in sections.json."""
    secs = load_sections(sections_path) if os.path.exists(sections_path) else []
    for txt in txt_paths:
        pts = load_txt_points(txt)
        name = os.path.splitext(os.path.basename(txt))[0]
        sec = Section(
            name=name,
            start_pos=pts[0],
            waypoints=pts[1:-1],
            goal=Goal(pts[-1], radius=goal_radius, max_speed=max_speed),
        )
        secs = [s for s in secs if s.name != name] + [sec]
        print(f"imported '{name}' from {txt} ({len(pts)} points, length {sec.route.length:.2f})")
    save_sections(sections_path, secs)


class SectionCurriculum:
    """Trains through sections consecutively, advancing when rolling success rate >= threshold."""

    def __init__(
        self,
        sections_path: str = "sections.json",
        section_names: Optional[Sequence[str]] = None,
        threshold: float = 0.85,
        window: int = 20,
    ):
        all_secs = load_sections(sections_path)
        if section_names is not None:
            by_name = {s.name: s for s in all_secs}
            missing = [n for n in section_names if n not in by_name]
            if missing:
                raise KeyError(f"Sections not found in {sections_path}: {missing}. Have: {list(by_name)}")
            self.sections = [by_name[n] for n in section_names]
        else:
            self.sections = all_secs

        if not self.sections:
            raise ValueError(f"No sections available in {sections_path}")

        self.threshold = threshold
        self.window = window
        self.index = 0
        self.recent: deque[bool] = deque(maxlen=window)

    @property
    def current(self) -> Section:
        return self.sections[self.index]

    @property
    def success_rate(self) -> float:
        return sum(self.recent) / len(self.recent) if self.recent else 0.0

    @property
    def done(self) -> bool:
        return self.index >= len(self.sections)

    @property
    def max_length(self) -> float:
        return max(s.route.length for s in self.sections)

    def bounds(self, margin: float = 1.0) -> Tuple[Point, Point]:
        """Combined (center, half-extent) across all sections for consistent observation scaling."""
        xs = [p[0] for s in self.sections for p in s.route.points]
        ys = [p[1] for s in self.sections for p in s.route.points]
        c = ((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2)
        h = (max(1.0, (max(xs) - min(xs)) / 2 + margin), max(1.0, (max(ys) - min(ys)) / 2 + margin))
        return c, h

    def record_episode(self, succeeded: bool) -> bool:
        """Record one episode outcome. Returns True when advancing to the next section."""
        if self.done:
            return False
        self.recent.append(bool(succeeded))
        if len(self.recent) == self.window and self.success_rate >= self.threshold:
            print(
                f"[curriculum] '{self.current.name}' reached "
                f"{self.success_rate:.0%} ({sum(self.recent)}/{self.window}) — advancing"
            )
            self.index += 1
            self.recent.clear()
            return True
        return False

    def state_dict(self) -> dict:
        return {"index": self.index, "recent": list(self.recent)}

    def load_state_dict(self, state: dict) -> None:
        self.index = int(state["index"])
        self.recent = deque(state.get("recent", []), maxlen=self.window)


def record(path: str, name: str, io_dir: str, goal_radius: float, max_speed: Optional[float] = None) -> None:
    """Interactive: save the start slot, then add waypoints and the goal from the live pot position."""
    from .protocol import CommandWriter, StateFileReader

    reader = StateFileReader(os.path.join(io_dir, "state.txt"))
    cmds = CommandWriter(os.path.join(io_dir, "command.txt"))

    def pot() -> Point:
        fr = reader.wait_next()
        return (round(fr.pot_x, 3), round(fr.pot_y, 3))

    input(f"Put the pot at rest at the START of '{name}' and press Enter... ")
    seq = cmds.send("save", name)
    while reader.wait_next().cmd_ack < seq:
        pass
    start = pot()
    print(f"saved slot '{name}' at {start}")
    wps: List[Point] = []
    while True:
        k = input("Enter = add waypoint at the pot, g = this is the GOAL, q = quit without saving: ").strip()
        if k == "q":
            return
        p = pot()
        if k == "g":
            break
        wps.append(p)
        print(f"waypoint {len(wps)}: {p}")
    sec = Section(name=name, start_pos=start, waypoints=wps, goal=Goal(p, goal_radius, max_speed))
    secs = load_sections(path) if os.path.exists(path) else []
    secs = [s for s in secs if s.name != name] + [sec]
    save_sections(path, secs)
    print(f"wrote '{name}' to {path} (route length {sec.route.length:.2f})")


def _live_pot(io_dir: str) -> Point:
    from .protocol import StateFileReader

    fr = StateFileReader(os.path.join(io_dir, "state.txt")).wait_next()
    return (round(fr.pot_x, 3), round(fr.pot_y, 3))


def save_start(path: str, name: str, io_dir: str) -> None:
    """Save the mod slot for a section's start and update start_pos to the live pot position."""
    from .protocol import CommandWriter, StateFileReader

    reader = StateFileReader(os.path.join(io_dir, "state.txt"))
    seq = CommandWriter(os.path.join(io_dir, "command.txt")).send("save", name)
    fr = reader.wait_next()
    while fr.cmd_ack < seq:
        fr = reader.wait_next()
    secs = load_sections(path)
    sec = next(s for s in secs if s.name == name)
    sec.start_slot, sec.start_pos = name, (round(fr.pot_x, 3), round(fr.pot_y, 3))
    save_sections(path, [Section(**s.to_json()) for s in secs])
    print(f"saved slot '{name}' at {sec.start_pos}; speed was {math.hypot(fr.pot_vx, fr.pot_vy):.2f} "
          f"(should be ~0)")


def save_template(io_dir: str) -> None:
    """Save the current pose as the one resetat uses (stand upright, hammer resting normally)."""
    from .protocol import CommandWriter, StateFileReader

    reader = StateFileReader(os.path.join(io_dir, "state.txt"))
    seq = CommandWriter(os.path.join(io_dir, "command.txt")).send("save", "_template")
    fr = reader.wait_next()
    while fr.cmd_ack < seq:
        fr = reader.wait_next()
    print("saved the current pose as the resetat template (agent_io/slots/_template.txt)")


def _find(secs: List[Section], name: str) -> Section:
    for s in secs:
        if s.name == name:
            return s
    raise SystemExit(f"No section '{name}'. Have: {[s.name for s in secs]} (python -m agent.sections show)")


def best_insert_index(sec: Section, point: Point) -> int:
    """Where in the waypoint list a new point fits: the slot that lengthens the route least."""
    pts = [sec.start_pos] + list(sec.waypoints) + [tuple(sec.goal.center)]
    extra = [math.dist(pts[i], point) + math.dist(point, pts[i + 1]) - math.dist(pts[i], pts[i + 1])
             for i in range(len(pts) - 1)]
    return min(range(len(extra)), key=extra.__getitem__)


def add_waypoint(path: str, name: str, point: Point, append: bool = False) -> int:
    """Add a waypoint. By default it is inserted where it fits along the route, so waypoints
    can be added in any order; append=True puts it last (just before the goal)."""
    secs = load_sections(path)
    sec = _find(secs, name)
    point = (round(float(point[0]), 3), round(float(point[1]), 3))
    i = len(sec.waypoints) if append else best_insert_index(sec, point)
    sec.waypoints.insert(i, point)
    save_sections(path, [Section(**s.to_json()) for s in secs])
    print(f"{name}: added waypoint {i + 1} of {len(sec.waypoints)} at {point}")
    show_section(Section(**sec.to_json()))
    return i


def remove_waypoint(path: str, name: str, number: Optional[int]) -> None:
    """Remove waypoint number N (1-based, as `show` lists them), or all of them if N is None."""
    secs = load_sections(path)
    sec = _find(secs, name)
    if number is None:
        sec.waypoints.clear()
        print(f"{name}: removed all waypoints")
    else:
        if not 1 <= number <= len(sec.waypoints):
            raise SystemExit(f"{name} has {len(sec.waypoints)} waypoints; pick 1..{len(sec.waypoints)}")
        p = sec.waypoints.pop(number - 1)
        print(f"{name}: removed waypoint {number} at {p}")
    save_sections(path, [Section(**s.to_json()) for s in secs])
    show_section(Section(**sec.to_json()))


def show_section(s: Section) -> None:
    print(f"{s.name}: route length {s.route.length:.2f}")
    print(f"   start  {s.start_pos}")
    for i, p in enumerate(s.waypoints):
        print(f"   {i + 1:>4}  {p}   progress {s.route.project(p)[0]:.2f}")
    print(f"   goal   {tuple(s.goal.center)}  radius {s.goal.radius}, "
          + ("any speed" if s.goal.max_speed is None else f"max speed {s.goal.max_speed}"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    io_default = os.environ.get("GOI_IO_DIR", "agent_io")
    r = sub.add_parser("record")
    r.add_argument("--file", default="sections.json")
    r.add_argument("--name", required=True)
    r.add_argument("--io-dir", default=io_default)
    r.add_argument("--goal-radius", type=float, default=1.0)
    r.add_argument("--max-speed", type=float, default=None, help="also require the pot slower than this in the goal (default: no speed check)")
    it = sub.add_parser("import-txt")
    it.add_argument("files", nargs="+", help="path .txt files in training order")
    it.add_argument("--file", default="sections.json")
    it.add_argument("--goal-radius", type=float, default=1.0)
    it.add_argument("--max-speed", type=float, default=None)
    ss = sub.add_parser("save-start")
    ss.add_argument("--file", default="sections.json")
    ss.add_argument("--name", required=True)
    ss.add_argument("--io-dir", default=io_default)
    st = sub.add_parser("save-template")
    st.add_argument("--io-dir", default=io_default)
    aw = sub.add_parser("add-waypoint")
    aw.add_argument("--file", default="sections.json")
    aw.add_argument("--name", required=True)
    aw.add_argument("--io-dir", default=io_default)
    aw.add_argument("--at", nargs=2, type=float, metavar=("X", "Y"), help="coordinates instead of the live pot")
    aw.add_argument("--append", action="store_true", help="put it last instead of where it fits along the route")
    rw = sub.add_parser("remove-waypoint")
    rw.add_argument("--file", default="sections.json")
    rw.add_argument("--name", required=True)
    g = rw.add_mutually_exclusive_group(required=True)
    g.add_argument("--number", type=int, help="waypoint number as `show` lists it")
    g.add_argument("--all", action="store_true")
    sh = sub.add_parser("show")
    sh.add_argument("--file", default="sections.json")
    a = ap.parse_args()
    if a.cmd == "record":
        record(a.file, a.name, a.io_dir, a.goal_radius, a.max_speed)
    elif a.cmd == "import-txt":
        import_txt(a.file, a.files, a.goal_radius, a.max_speed)
    elif a.cmd == "save-template":
        save_template(a.io_dir)
    elif a.cmd == "save-start":
        save_start(a.file, a.name, a.io_dir)
    elif a.cmd == "add-waypoint":
        add_waypoint(a.file, a.name, tuple(a.at) if a.at else _live_pot(a.io_dir), append=a.append)
    elif a.cmd == "remove-waypoint":
        remove_waypoint(a.file, a.name, None if a.all else a.number)
    else:
        for s in load_sections(a.file):
            show_section(s)