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
                        mean_max_q=round(mean_max_q, 3), mean_chosen_q=round(mean_chosen_q, 3), **cur_cols)
            outcome = episode_outcome(info, ended)
            if outcome in counts:
                counts[outcome] += 1
                first_at.setdefault(outcome, episode)
            episodes_run += 1
            if cur is not None and cur.cfg.mode != "none":
                where = f" | start {meta['start_index']}, goal {meta['goal_index']}"
            elif sec_cur is not None:
                where = f" | {sec_name} ({len(sec_cur.recent)}/{sec_cur.window}: {sec_cur.success_rate:.0%})"
            else:
                where = ""
            print(f"ep {episode:5d} | {outcome:<8} | {length:4d} steps | reward {ret:7.2f} | "
                  f"best progress {info['best_progress']:6.2f} | epsilon {eps:.2f} | "
                  f"mean q {mean_max_q:6.2f} (chosen {mean_chosen_q:6.2f}) | "
                  f"loss {'-' if ml is None else f'{ml:.2f}'}{where}", flush=True)
            if episode % args.print_every == 0:
                if cur is not None and cur.cfg.mode != "none":
                    print(f"         {cur.describe()}")
                guard = getattr(getattr(env, "backend", None), "cursor", None)
                if guard is not None and guard.available:
                    print(f"         {guard.summary()}")
            if advanced:
                if cur is not None:
                    new_eps = agent.bump_epsilon(agent.cfg.eps_start, max_eps=agent.cfg.eps_start,
                                                 decay_steps=agent.cfg.eps_decay_steps)
                    print(f"[curriculum] advanced to {cur.describe()}, epsilon -> {new_eps:.2f}", flush=True)
                elif sec_cur is not None:
                    agent.save(os.path.join(args.run_dir, f"{sec_name}.pt"), checkpoint_extra())
                    if sec_cur.done:
                        print("[curriculum] all sections completed!", flush=True)
                        episode += 1
                        break
                    if args.steps:
                        target_steps = agent.steps + args.steps
                    if args.episodes:
                        target_episodes = (episode + 1) + args.episodes
                    new_eps = agent.bump_epsilon(agent.cfg.eps_start, max_eps=agent.cfg.eps_start,
                                                 decay_steps=agent.cfg.eps_decay_steps)
                    print(f"[curriculum] now training section '{sec_cur.current.name}' "
                          f"({sec_cur.index + 1}/{len(sec_cur.sections)}), epsilon -> {new_eps:.2f}", flush=True)
                    best_train = -1e9
                stagnant_eps = 0
                best_prog_window = -1e9
            elif args.stagnant_episodes > 0 and agent.steps >= agent.cfg.learning_starts:
                if info["success"]:
                    stagnant_eps = 0
                    best_prog_window = max(best_prog_window, info["best_progress"])
                elif info["best_progress"] > best_prog_window + args.stagnant_min_gain:
                    best_prog_window = info["best_progress"]
                    stagnant_eps = 0
                else:
                    stagnant_eps += 1
                    if stagnant_eps >= args.stagnant_episodes:
                        new_eps = agent.bump_epsilon(args.eps_bump, max_eps=args.eps_bump_max,
                                                     decay_steps=args.eps_bump_decay)
                        print(f"[stagnation] {stagnant_eps} episodes without progress; bumped epsilon to {new_eps:.2f}",
                              flush=True)
                        stagnant_eps = 0
                        best_prog_window = info["best_progress"]
            if args.env == "game" or cur is not None or sec_cur is not None:
                ep_score = ((1000.0 + info["best_progress"] - 0.01 * length) if info["success"]
                            else info["best_progress"] if env.section is not None
                            else info["best_height"] - start)
                if ep_score > best_train:
                    best_train = ep_score
                    agent.save(os.path.join(args.run_dir, "best.pt"), checkpoint_extra())
            episode += 1
            # Keep the best greedy policy too (only cheap on the mock; on the game it costs real time).
            if args.env == "mock" and cur is None and sec_cur is None and args.eval_every and episode % args.eval_every == 0:
                h = np.mean([_greedy_score(env, agent) for _ in range(5)])
                if h > best_eval:
                    best_eval = h
                    agent.save(os.path.join(args.run_dir, "best.pt"), {"episode": episode, "eval_height": h})
    except KeyboardInterrupt:
        # Close the aborted episode in the sequence buffer so a resumed run never stitches episodes together.
        if is_recurrent and len(agent.buffer) > 0:
            agent.buffer.ep_ends[(agent.buffer.idx - 1) % agent.buffer.capacity] = 1.0
            agent.reset_hidden()
        print("Interrupted, saving checkpoint (don't press Ctrl+C again)...")
        episode += 1
    finally:
        path = os.path.join(args.run_dir, "latest.pt")
        agent.save(path, checkpoint_extra(), with_buffer=not args.no_save_buffer)
        log.close()
        print(outcome_summary(counts, first_at, episodes_run), flush=True)
        print(f"Saved {path} at step {agent.steps}" + ("" if args.no_save_buffer else f" with {len(agent.buffer)} "
              "buffered transitions") + f". Resume with --resume --run-dir {args.run_dir}")


def _greedy_score(env: GOIEnv, agent: DTQNAgent) -> float:
    """Success counts most, then fewer steps; without a section, height gained."""
    obs = env.reset()
    _reset_agent_state(agent)
    start, n = env.frame.pot_y, 0
    while True:
        obs, _, term, trunc, info = env.step(agent.act(obs, greedy=True))
        n += 1
        if term or trunc:
            if env.section is None:
                return info["best_height"] - start
            return (100.0 - 0.1 * n) if info["success"] else info["best_progress"]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--agent", choices=["dqn", "DTQN"], default="DTQN",
                    help="agent architecture: DTQN (GRU + sequence replay, default) or dqn (feedforward MLP)")
    ap.add_argument("--env", choices=["mock", "game"], default="mock")
    ap.add_argument("--io-dir", help="folder with state.txt/command.txt (default: $GOI_IO_DIR or ./agent_io)")
    ap.add_argument("--sections", help="sections.json (pass without --section to train all sections consecutively)")
    ap.add_argument("--section", help="train one model for this section")
    ap.add_argument("--section-names", nargs="+", default=None,
                    help="subset/order of section names in --sections to train consecutively")
    ap.add_argument("--points", default=None,
                    help="curriculum: a file of ordered rest poses, start first and goal last (path.txt, one 'x, y' per "
                         "line, or points.json), or 'mock' with --env mock. One model for the whole route. Default on the "
                         "real game: path.txt in the current folder, if it exists and --section/--sections isn't given.")
    ap.add_argument("--curriculum", choices=["none", "forward"], default="none",
                    help="with --points: none (default) = every episode starts at point 0 and aims for the final "
                         "point; forward = the goal starts a few points out and moves toward the final point as it succeeds")
    ap.add_argument("--from-start", action="store_true", help=argparse.SUPPRESS)  # same as the default, kept so old commands work
    ap.add_argument("--stage-size", type=int, default=5, help="forward curriculum: points added per stage")
    ap.add_argument("--advance-threshold", type=float, default=0.85, help="success rate needed to advance a stage/section")
    ap.add_argument("--advance-window", type=int, default=20, help="...measured over this many episodes of the stage/section")
    ap.add_argument("--mix", type=float, default=0.2, help="share of episodes started from earlier stages")
    ap.add_argument("--goal-radius", type=float, default=None,
                    help="curriculum: success = the pot gets within this distance of the goal point (default 2.0)")
    ap.add_argument("--goal-max-speed", type=float, default=None,
                    help="curriculum: also require the pot slower than this in the goal (default: no speed check)")
    ap.add_argument("--run-dir", default=None,
                    help="default: runs/<section>, runs/<sections file>, or runs/<points file> (adds _DTQN for --agent DTQN)")
    ap.add_argument("--steps", type=int, default=None,
                    help="optional cap: also stop after this many env steps (macro-actions) in this run (a resumed "
                         "run adds these); with no --steps the run is limited by --episodes only")
    ap.add_argument("--episodes", type=int, default=None,
                    help="stop after this many episodes in this run (default 200; a resumed run adds these); if "
                         "--steps is also given, whichever comes first")
    ap.add_argument("--max-steps", type=int, default=None, help="episode length cap (game default 1000)")
    ap.add_argument("--action-mode", choices=["offset", "closed_loop"], default="offset",
                    help="offset = dLearn.py mouse deltas (default); closed_loop = steer to calibrated targets")
    ap.add_argument("--num-angles", type=int, default=None,
                    help="hammer directions (default 16; x2 radii = actions). 8 -> 16 actions, faster learning")
    ap.add_argument("--recenter-cursor", choices=["off", "episode", "edge"], default="episode",
                    help="put the OS cursor back at the game window's center: never, once per episode, or also "
                         "before any move that would hit a screen edge (real game only)")
    ap.add_argument("--resync", action="store_true",
                    help="offset mode: correct offset drift from the reported hammer target")
    ap.add_argument("--stall-steps", type=int, default=None,
                    help="opt in: truncate after N steps with no new best progress (default: off, so episodes end "
                         "only on success, death or --max-steps)")
    ap.add_argument("--death-penalty", type=float, default=None, help="penalty when the pot falls out of the section")
    ap.add_argument("--success-bonus", type=float, default=None, help="reward bonus on reaching the goal")
    ap.add_argument("--no-death", action="store_true", help="never end an episode for falling out of the section")
    ap.add_argument("--fall-penalty", type=float, default=None,
                    help="penalty per fall that lands with no forward route progress (default 0 = off)")
    ap.add_argument("--obs-mode", choices=["basic", "full"], default="basic")
    ap.add_argument("--time-scale", type=float, default=None, help="experimental game speed-up")
    ap.add_argument("--resume", nargs="?", const="auto", default=None,
                    help="continue training: no value = <run-dir>/latest.pt, or a .pt path")
    ap.add_argument("--no-save-buffer", action="store_true",
                    help="don't save/load the replay buffer with checkpoints (saved by default)")
    ap.add_argument("--no-transitions", action="store_true", help="don't write transitions.csv")
    ap.add_argument("--checkpoint-every", type=int, default=2_000)
    ap.add_argument("--eval-every", type=int, default=25, help="mock only: greedy eval every N episodes")
    ap.add_argument("--print-every", type=int, default=10)
    ap.add_argument("--eval", type=int, default=0, help="run N evaluation episodes instead of training")
    ap.add_argument("--policy", choices=["agent", "dqn", "DTQN", "random"], default="agent")
    ap.add_argument("--seed", type=int, default=0)
    # DQN / DTQN knobs worth sweeping
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--train-every", type=int, default=None)
    ap.add_argument("--eps-decay-steps", type=int, default=None)
    ap.add_argument("--learning-starts", type=int, default=None)
    ap.add_argument("--no-double", action="store_true")
    # DTQN-specific knobs
    ap.add_argument("--rnn-hidden", type=int, default=None, help="DTQN GRU hidden size (default 128)")
    ap.add_argument("--rnn-layers", type=int, default=None, help="DTQN number of GRU layers (default 1)")
    ap.add_argument("--seq-len", type=int, default=None, help="DTQN BPTT sequence length (default 16)")
    ap.add_argument("--burn-in", type=int, default=None, help="DTQN burn-in steps per sequence (default 4)")
    # stagnation-based epsilon bump
    ap.add_argument("--stagnant-episodes", type=int, default=15,
                    help="bump epsilon after this many episodes without success or progress gain (0 = off)")
    ap.add_argument("--stagnant-min-gain", type=float, default=0.25,
                    help="minimum best_progress gain to reset the stagnation counter")
    ap.add_argument("--eps-bump", type=float, default=0.25, help="epsilon increase on stagnation")
    ap.add_argument("--eps-bump-max", type=float, default=0.7, help="cap for stagnation-bumped epsilon")
    ap.add_argument("--eps-bump-decay", type=int, default=2_000, help="env steps to decay the epsilon boost back to 0")
    args = ap.parse_args(argv)
    if args.episodes is None and args.steps is None:
        args.episodes = 200
    if args.from_start and args.points is None and not args.section and not args.sections and args.env == "mock":
        args.points = "mock"
    if args.points is None and not args.section and not args.sections and args.env == "game" and os.path.exists("path.txt"):
        args.points = "path.txt"
        print("Using path.txt from the current folder (pass --section or --sections to train sections instead).")
    if args.points and (args.section or args.sections):
        raise SystemExit("Use either --points (one model for the whole route) or --section/--sections, not both.")
    if args.run_dir is None:
        if args.section:
            name = args.section
        elif args.sections:
            name = os.path.splitext(os.path.basename(args.sections))[0]
        elif args.points:  # named after the points file: path.txt -> runs/path
            name = os.path.splitext(os.path.basename(args.points))[0]
            name += "" if args.curriculum == "none" else "_forward"
        else:
            name = "default"
        if args.agent == "DTQN":
            name += "_DTQN"
        args.run_dir = os.path.join("runs", name)

    if not args.resume and not args.eval:
        old = archive_old_run(args.run_dir)
        if old:
            print(f"{args.run_dir} already held an earlier run. Starting fresh with a new network; the old run "
                  f"was moved to {old}. (Use --resume to continue it instead.)", flush=True)

    cur = build_curriculum(args)
    sec_cur = build_section_curriculum(args)
    initial_section = cur.full_section() if cur else (sec_cur.current if sec_cur else "from-args")
    env = make_env(args, initial_section)
    if sec_cur is not None:
        env.set_bounds(*sec_cur.bounds(), sec_cur.max_length)
    if args.agent == "DTQN":
        dcfg = DTQNConfig(seed=args.seed, gamma=env.cfg.gamma)
    else:
        dcfg = DQNConfig(seed=args.seed, gamma=env.cfg.gamma)
    if args.lr is not None:
        dcfg.lr = args.lr
    if args.batch_size is not None:
        dcfg.batch_size = args.batch_size
    if args.train_every is not None:
        dcfg.train_every = args.train_every
    if args.eps_decay_steps is not None:
        dcfg.eps_decay_steps = args.eps_decay_steps
    if args.learning_starts is not None:
        dcfg.learning_starts = args.learning_starts
    if args.no_double:
        dcfg.double_dqn = False
    if isinstance(dcfg, DTQNConfig):
        if args.rnn_hidden is not None:
            dcfg.rnn_hidden = args.rnn_hidden
        if args.rnn_layers is not None:
            dcfg.rnn_layers = args.rnn_layers
        if args.seq_len is not None:
            dcfg.seq_len = args.seq_len
        if args.burn_in is not None:
            dcfg.burn_in = args.burn_in
        dcfg.__post_init__()
    agent = (
        DTQNAgent(env.obs_dim, env.num_actions, dcfg)
    )
    extra = {}
    eval_policy = args.agent if args.policy == "agent" else args.policy
    if args.eval and eval_policy != "random" and not args.resume:
        args.resume = "auto"  # evaluating a fresh random network is never what you want
    if args.resume == "auto":
        args.resume = os.path.join(args.run_dir, "latest.pt")
        if args.eval and not os.path.exists(args.resume):
            raise SystemExit(f"No trained model at {args.resume}. Train first, or pass --resume path\\to\\model.pt "
                             f"(or --run-dir for the run folder).")
    if args.resume:
        extra = agent.load(args.resume, with_buffer=not args.no_save_buffer and not args.eval)
        if cur is not None and "curriculum" in extra:
            cur.load_state_dict(extra["curriculum"])
            print(f"Curriculum resumed: {cur.describe()}")
        if sec_cur is not None and "section_curriculum" in extra:
            sec_cur.load_state_dict(extra["section_curriculum"])
            if not sec_cur.done:
                env.set_section(sec_cur.current)
                print(f"Section curriculum resumed at '{sec_cur.current.name}' "
                      f"({sec_cur.index + 1}/{len(sec_cur.sections)})")
        print(f"Resumed from {args.resume} at step {agent.steps} (episode {extra.get('episode', 0)}, "
              f"epsilon {agent.epsilon():.2f}, buffer {len(agent.buffer)})")

    try:
        if args.eval:
            run_eval(env, agent, args.eval, eval_policy, args.seed,
                     os.path.join(args.run_dir, f"eval_{eval_policy}.csv"))
            return
        os.makedirs(args.run_dir, exist_ok=True)
        with open(os.path.join(args.run_dir, "config.json"), "w") as f:
            json.dump({"agent": args.agent, "env": to_dict(env.cfg), "dqn": to_dict(dcfg), "args": vars(args),
                       "section": env.section.to_json() if env.section else None,
                       "sections": [s.name for s in sec_cur.sections] if sec_cur else None,
                       "curriculum": ({"points": cur.points, **vars(cur.cfg)} if cur else None)}, f, indent=2)
        if cur is not None:
            print(f"Route: {cur.n} points, length {cur.total_length:.1f}. "
                  + (f"Forward curriculum, {cur.describe()}" if cur.cfg.mode != "none"
                     else f"Every episode starts at point 0 and aims for point {cur.last}."))
        elif sec_cur is not None:
            print(f"Section curriculum: {[s.name for s in sec_cur.sections]} "
                  f"(advance at {sec_cur.threshold:.0%} over {sec_cur.window} episodes)")
        train(env, agent, args, extra, cur, sec_cur)
    finally:
        env.close()


if __name__ == "__main__":
    main()