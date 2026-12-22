from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, fields
from typing import Optional

STATE_VERSION = "v5"
STATE_FIELDS = 20


@dataclass(frozen=True)
class Frame:
    frame: int
    time: float
    pot_x: float
    pot_y: float
    pot_vx: float
    pot_vy: float
    hammer_angle: float
    hammer_w: float
    hammer_dx: float
    hammer_dy: float
    target_dx: float
    target_dy: float
    hammer_contact: int
    pot_contact: int
    cmd_ack: int
    cmd_ok: int = 1
    paused: int = 0
    deaths: int = 0
    dying: int = 0

    def as_list(self) -> list:
        return [getattr(self, f.name) for f in fields(self)]

    @staticmethod
    def field_names() -> list:
        return [f.name for f in fields(Frame)]


def parse_state_line(text: str) -> Optional[Frame]:
    if not text or not text.endswith("\n"):
        return None
    parts = text.strip().split(",")
    if len(parts) != STATE_FIELDS or parts[0] != STATE_VERSION:
        return None
    try:
        frame = int(parts[1])
        floats = [float(p) for p in parts[2:13]]
        flags = [int(p) for p in parts[13:20]]
    except ValueError:
        return None
    if any(math.isnan(v) or math.isinf(v) for v in floats[:7]):
        return None
    return Frame(frame, *floats, *flags)


class StateFileReader:
    def __init__(self, path: str, poll_interval: float = 0.001):
        self.path = path
        self.poll_interval = poll_interval
        self.last_frame: Optional[int] = None

    def read_latest(self) -> Optional[Frame]:
        try:
            with open(self.path, "r", newline="") as f:
                text = f.read()
        except (FileNotFoundError, PermissionError, OSError):
            return None
        return parse_state_line(text)

    def wait_next(self, timeout: float = 2.0) -> Frame:
        deadline = time.monotonic() + timeout
        while True:
            fr = self.read_latest()
            if fr is not None and (self.last_frame is None or fr.frame > self.last_frame):
                self.last_frame = fr.frame
                return fr
            if fr is not None and self.last_frame is not None and fr.frame < self.last_frame:
                self.last_frame = fr.frame
                return fr
            if time.monotonic() > deadline:
                raise TimeoutError(
                    f"No new frame in {self.path} for {timeout}s. Is the game running with the mod, "
                    f"and does --io-dir match the mod's AgentIO.Directory setting?"
                )
            time.sleep(self.poll_interval)


class CommandWriter:
    def __init__(self, path: str):
        self.path = path
        self.seq = int(time.time())

    def send(self, command: str, *args, retries: int = 50) -> int:
        self.seq += 1
        line = ",".join([str(self.seq), command] + [str(a) for a in args]) + "\n"
        tmp = self.path + ".tmp"
        for _ in range(retries):
            try:
                with open(tmp, "w", newline="") as f:
                    f.write(line)
                os.replace(tmp, self.path)
                return self.seq
            except PermissionError:
                time.sleep(0.005)
        raise RuntimeError(f"Could not write {self.path}")