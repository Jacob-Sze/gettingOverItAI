"""Train or evaluate the DTQN / DQN agent.

Real game (Windows, game running with the mod):
    python -m agent.train --env game --io-dir "<game folder>/agent_io"                     # path.txt, from point 0
    python -m agent.train --env game --sections sections.json --section s01 --io-dir ...   # one section
    python -m agent.train --env game --sections sections.json --io-dir ...                 # all sections consecutively

Mock (any OS, no game):
    python -m agent.train --env mock --section ledge1 --episodes 200
    python -m agent.train --env mock --points mock
    python -m agent.train --env mock --section ledge1 --agent dqn                          # feedforward baseline

Run folders default to runs/<section> (--section), runs/<sections file name> (--sections),
or runs/<points file name> (path.txt -> runs/path), with a _DTQN suffix when --agent DTQN is active.
Pause: F8, Escape, or another window (the game freezes and no mouse input is sent).
Stop: Ctrl+C once saves latest.pt and the replay buffer. Resume: --resume [path].
Evaluate: --eval N [--policy random].
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from typing import Optional

import numpy as np

from .config import DQNConfig, DTQNConfig, EnvConfig, to_dict
from .dqn import DTQNAgent
from .env import GOIEnv
from .logger import RunLogger


def load_section(args):
    if not args.section:
        return None
    if args.sections:
        from .sections import get_section

        return get_section(args.sections, args.section)
    if args.env == "mock":
        from .mock_env import mock_sections

        secs = {s.name: s for s in mock_sections()}
        if args.section not in secs:
            raise SystemExit(f"Unknown mock section '{args.section}'. Have: {sorted(secs)}")
        return secs[args.section]
    raise SystemExit("--section on the real game needs --sections sections.json")


def _apply_overrides(cfg: EnvConfig, args) -> EnvConfig:
    cfg.action_mode = args.action_mode
    if args.num_angles is not None:
        cfg.num_angles = args.num_angles
    cfg.resync_offset = args.resync
    cfg.recenter_cursor = args.recenter_cursor
    if args.stall_steps is not None:
        cfg.stall_steps = args.stall_steps or None
    if args.fall_penalty is not None:
        cfg.fall_penalty = args.fall_penalty
    if args.death_penalty is not None:
        cfg.death_penalty = args.death_penalty
    if args.success_bonus is not None:
        cfg.success_bonus = args.success_bonus
    if args.no_death:
        cfg.death_below_start = cfg.death_behind_start = None
    return cfg


def build_curriculum(args):
    """Curriculum over a points file (or "mock" for the mock staircase), or None."""
    if not args.points:
        return None
    from .curriculum import Curriculum, CurriculumConfig, describe_points, load_points

    opts = {}
    if args.points == "mock":
        if args.env != "mock":
            raise SystemExit("--points mock is only for --env mock")
        from .mock_env import mock_points

        pts = mock_points()
        opts = {"goal_radius": 0.7}
    else:
        try:
            pts, opts = load_points(args.points)
        except FileNotFoundError:
            raise SystemExit(f"Points file '{args.points}' not found (looked in {os.getcwd()}).") from None
        except ValueError as e:
            raise SystemExit(f"Could not read the points file: {e}") from None
        print(f"Read {describe_points(pts)} from {args.points}", flush=True)
    cc = CurriculumConfig(mode=args.curriculum, stage_size=args.stage_size, threshold=args.advance_threshold,
                          window=args.advance_window, mix=args.mix)
    for k in ("goal_radius", "goal_max_speed"):  # points.json may set them; the command line wins
        if opts.get(k) is not None:
            setattr(cc, k, float(opts[k]))
    if args.goal_radius is not None:
        cc.goal_radius = args.goal_radius
    if args.goal_max_speed is not None:
        cc.goal_max_speed = args.goal_max_speed
    return Curriculum(pts, cc, seed=args.seed)


def build_section_curriculum(args):
    """Consecutive curriculum over sections.json when --sections is given without --section."""
    if not args.sections or args.section:
        return None
    from .sections import SectionCurriculum

    return SectionCurriculum(
        sections_path=args.sections,
        section_names=args.section_names,
        threshold=args.advance_threshold,
        window=args.advance_window,
    )


def make_env(args, section="from-args") -> GOIEnv:
    if isinstance(section, str):
        section = load_section(args)
    if args.env == "mock":
        from .mock_env import MockBackend

        cfg = EnvConfig(max_steps=args.max_steps or (150 if section else 200), pos_center=(9.0, 4.0),
                        pos_scale=(10.0, 5.0), obs_mode=args.obs_mode)
        _apply_overrides(cfg, args)
        return GOIEnv(MockBackend(cfg, seed=args.seed), cfg, section=section, seed=args.seed)
    from .actions import GameBackend

    cfg = EnvConfig(obs_mode=args.obs_mode, time_scale=args.time_scale)
    if args.io_dir:
        cfg.io_dir = args.io_dir
    if args.max_steps:
        cfg.max_steps = args.max_steps
    _apply_overrides(cfg, args)
    return GOIEnv(GameBackend(cfg), cfg, section=section, seed=args.seed)


def _reset_agent_state(agent) -> None:
    if hasattr(agent, "reset_hidden"):
        agent.reset_hidden()


def run_eval(env: GOIEnv, agent, episodes: int, policy: str, seed: int, csv_path: Optional[str] = None) -> dict:
    rng = np.random.default_rng(seed)
    rows = []
    gains, returns, succ, died, prog, lengths = [], [], [], [], [], []
    for ep in range(episodes):
        obs = env.reset()
        _reset_agent_state(agent)
        ret, start, n = 0.0, env.frame.pot_y, 0
        while True:
            a = int(rng.integers(env.num_actions)) if policy == "random" else agent.act(obs, greedy=True)
            obs, r, term, trunc, info = env.step(a)
            ret, n = ret + r, n + 1
            if term or trunc:
                break
        gains.append(info["best_height"] - start)
        returns.append(ret)
        succ.append(info["success"])
        died.append(info["died"])
        prog.append(info["best_progress"])
        lengths.append(n)
        rows.append([ep, "Success" if info["success"] else "Died" if info["died"] else "Step cap",
                     n, round(prog[-1], 4), round(ret, 4)])
        print(f"eval ep {ep}: success {int(info['success'])}, died {int(info['died'])}, steps {n}, best progress {prog[-1]:.2f}, "
              f"height gained {gains[-1]:.2f}, return {ret:.2f}")
    out = {"policy": policy, "episodes": episodes, "section": env.section.name if env.section else None,
           "success_rate": float(np.mean(succ)), "death_rate": float(np.mean(died)), "mean_steps": float(np.mean(lengths)),
           "mean_best_progress": float(np.mean(prog)),
           "route_length": env.section.route.length if env.section else None,
           "mean_height_gain": float(np.mean(gains)), "mean_return": float(np.mean(returns))}
    print(json.dumps(out, indent=2))
    if csv_path:
        os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["episode", "outcome", "steps", "best_progress", "return"])
            w.writerows(rows)
            w.writerow([])
            w.writerow(["success_rate", out["success_rate"], "mean_best_progress", out["mean_best_progress"], ""])
        print(f"Wrote {csv_path}", flush=True)
    return out


OUTCOMES = ("Success", "Died", "Stalled", "Step cap")


def episode_outcome(info: dict, ended: bool) -> str:
    """Success (reached the goal), Died (the water), Stalled (opt-in limit), Step cap, or Stopped (the
    run's step budget ran out mid-episode)."""
    if info["success"]:
        return "Success"
    if info["died"]:
        return "Died"
    if info["stalled"]:
        return "Stalled"
    return "Step cap" if ended else "Stopped"


def past_outcomes(run_dir: str) -> dict:
    """{outcome: episode number of its first occurrence} for the episodes already logged in this run
    folder (for --resume)."""
    first: dict = {}
    path = os.path.join(run_dir, "episodes.csv")
    if os.path.exists(path):
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                key = ("Success" if row.get("success") == "1" else "Died" if row.get("died") == "1"
                       else "Stalled" if row.get("stalled") == "1" else "Step cap")
                first.setdefault(key, int(row["episode"]))
    return first


RUN_FILES = ("episodes.csv", "transitions.csv", "latest.pt", "latest_buffer.npz", "best.pt", "config.json")


def archive_old_run(run_dir: str) -> Optional[str]:
    """A fresh start (no --resume) never mixes with an earlier run: if the folder already holds one,
    rename it to <run_dir>_old_<timestamp> and return that name."""
    if not any(os.path.exists(os.path.join(run_dir, f)) for f in RUN_FILES):
        return None
    new = f"{run_dir.rstrip('/' + os.sep)}_old_{time.strftime('%Y%m%d-%H%M%S')}"
    while os.path.exists(new):
        new += "_"
    os.rename(run_dir, new)
    return new


def outcome_summary(counts: dict, first: dict, episodes: int) -> str:
    """The end-of-run totals: how many of each outcome this run, and when each first happened."""
    lines = [f"Run finished: {episodes} episode{'s' if episodes != 1 else ''} this run"]
    for name in OUTCOMES:
        if name == "Stalled" and not counts.get(name) and name not in first:
            continue
        when = f"first at episode {first[name]}" if name in first else "not yet"
        lines.append(f"  {name}: {counts.get(name, 0)} ({when})")
    return "\n".join(lines)


def train(env: GOIEnv, agent: DTQNAgent, args, extra: dict, cur=None, sec_cur=None) -> None:
    log = RunLogger(args.run_dir, log_transitions=not args.no_transitions)
    episode = extra.get("episode", 0)
    t0 = time.time()
    target_steps = agent.steps + args.steps if args.steps else float("inf")
    target_episodes = episode + args.episodes if args.episodes else None
    first_at = past_outcomes(args.run_dir)  # first-occurrence episodes carry over a resume
    counts = {k: 0 for k in OUTCOMES}  # this run only
    episodes_run = 0
    best_eval = -1e9
    best_train = extra.get("best_train", -1e9)
    stagnant_eps = extra.get("stagnant_eps", 0)
    best_prog_window = extra.get("best_prog_window", -1e9)
    is_recurrent = isinstance(agent, DTQNAgent)
    try:
        def checkpoint_extra(**more) -> dict:
            d = {
                "episode": episode,
                "best_train": best_train,
                "stagnant_eps": stagnant_eps,
                "best_prog_window": best_prog_window,
                **more,
            }
            if cur is not None:
                d["curriculum"] = cur.state_dict()
            if sec_cur is not None:
                d["section_curriculum"] = sec_cur.state_dict()
            return d

        while agent.steps < target_steps and (target_episodes is None or episode < target_episodes):
            if sec_cur is not None and sec_cur.done:
                break
            meta = {}
            if cur is not None:
                sec, meta = cur.sample()
                env.set_section(sec)
            elif sec_cur is not None:
                env.set_section(sec_cur.current)
            obs = env.reset()
            _reset_agent_state(agent)
            start = env.frame.pot_y
            ret, losses, length, falls = 0.0, [], 0, 0
            max_qs, chosen_qs = [], []
            while True:
                a = agent.act(obs)
                max_qs.append(float(np.max(agent.last_q)))
                chosen_qs.append(float(agent.last_q[a]))
                prev = env.frame
                obs2, r, term, trunc, info = env.step(a)
                hit_budget = (agent.steps + 1) >= target_steps
                if is_recurrent:
                    loss = agent.observe(obs, a, r, obs2, term, truncated=trunc or hit_budget)
                else:
                    loss = agent.observe(obs, a, r, obs2, term)
                if loss is not None:
                    losses.append(loss)
                log.transition(episode, length, prev, a, r, info["frame"], term, trunc, info["frames_held"])
                obs, ret, length = obs2, ret + r, length + 1
                falls += info["falls"]
                if agent.steps % args.checkpoint_every == 0:
                    agent.save(os.path.join(args.run_dir, "latest.pt"), checkpoint_extra(),
                               with_buffer=not args.no_save_buffer)
                if term or trunc or agent.steps >= target_steps:
                    break
            ended = term or trunc
            eps = agent.epsilon()
            ml = float(np.mean(losses)) if losses else None
            mean_max_q = float(np.mean(max_qs))
            mean_chosen_q = float(np.mean(chosen_qs))
            cur_cols, advanced = {}, False
            sec_name = env.section.name if env.section else None
            if cur is not None:
                advanced = cur.record(bool(info["success"]), bool(meta["from_frontier"]))
                cur_cols = dict(meta, stage=meta["stage"] + 1, stage_success_rate=None if cur.last_rate is None else round(cur.last_rate, 3),
                                advanced=int(advanced))
            elif sec_cur is not None:
                sec_idx = sec_cur.index
                advanced = sec_cur.record_episode(bool(info["success"]))
                rate = 1.0 if advanced else sec_cur.success_rate
                cur_cols = dict(stage=sec_idx + 1, section=sec_name,
                                stage_success_rate=round(rate, 3), advanced=int(advanced))
            log.episode(episode=episode, env_steps=agent.steps, length=length, **{"return": round(ret, 4)},
                        success=int(info["success"]), died=int(info["died"]), falls=falls,
                        stalled=int(info["stalled"]),
                        best_progress=round(info["best_progress"], 4),
                        route_length=round(cur.total_length if cur is not None else env.section.route.length, 4) if env.section else None,
                        best_height=round(info["best_height"], 4), start_height=round(start, 4),
                        epsilon=round(eps, 4), mean_loss=None if ml is None else round(ml, 5),
                        wall_s=round(time.time() - t0, 1),
                        mean_max_