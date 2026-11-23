"""Run with:  python -m pytest tests -q"""

import math
import os

import numpy as np
import pytest

from agent.actions import GameBackend, mouse_delta
from agent.config import DQNConfig, EnvConfig
from agent.dqn import DQNAgent, ReplayBuffer
from agent.env import GOIEnv
from agent.features import observe
from agent.mock_env import MockBackend, make_mock_env
from agent.protocol import CommandWriter, Frame, StateFileReader, parse_state_line
from agent.reward import RewardShaper
from agent.sections import Goal, Polyline, Section, add_waypoint, get_section, remove_waypoint, save_sections

LINE = "v5,120,2.4,1.5,-3.25,0.5,-0.1,12.5,0.8,-0.4,1.0,-0.5,1,0,7,1,0,2,0\n"


# ---------- protocol ----------

def test_parse_full_line():
    fr = parse_state_line(LINE)
    assert fr is not None
    assert fr.frame == 120 and fr.pot_x == 1.5 and fr.pot_y == -3.25
    assert fr.hammer_contact == 1 and fr.pot_contact == 0 and fr.cmd_ack == 7 and fr.cmd_ok == 1
    assert fr.paused == 0 and fr.deaths == 2 and fr.dying == 0


@pytest.mark.parametrize("text", [
    "", LINE[:-1], LINE[:30], LINE[:30] + "\n", "v4" + LINE[2:], LINE.replace(",7,1,0,2,0\n", ",7,1,0\n"), LINE.replace("1.5", "abc"),
    "1100.64, 585.51, 2, 0, 184",  # the old screen-pixel format
])
def test_parse_rejects_partial_or_bad(text):
    assert parse_state_line(text) is None


def test_parse_allows_nan_hammer():
    fr = parse_state_line("v5,1,0.0,0,0,0,0,0,NaN,NaN,NaN,NaN,-1,-1,0,1,0,0,0\n")
    assert fr is not None and math.isnan(fr.hammer_dx)


def test_reader_returns_each_frame_once(tmp_path):
    p = tmp_path / "state.txt"
    p.write_text(LINE)
    r = StateFileReader(str(p))
    assert r.wait_next(0.1).frame == 120
    with pytest.raises(TimeoutError):
        r.wait_next(0.05)  # same frame again -> no new data
    p.write_text(LINE.replace("v5,120", "v5,121"))
    assert r.wait_next(0.1).frame == 121


def test_command_writer(tmp_path):
    w = CommandWriter(str(tmp_path / "command.txt"))
    s1 = w.send("save", "default")
    s2 = w.send("reset", "default", "0.0100", "-0.0200")
    assert s2 == s1 + 1
    assert (tmp_path / "command.txt").read_text() == f"{s2},reset,default,0.0100,-0.0200\n"


# ---------- features / reward / actions ----------

def test_observation_shapes_and_range():
    fr = parse_state_line(LINE)
    for mode, dim in [("basic", 7), ("full", 11)]:
        cfg = EnvConfig(obs_mode=mode)
        o = observe(fr, cfg)
        assert o.shape == (dim,) and o.dtype == np.float32
        assert np.all(np.abs(o) <= 3.0)


def test_action_table_offset_default():
    cfg = EnvConfig()
    assert cfg.action_mode == "offset"
    t = cfg.action_targets()
    assert len(t) == cfg.num_actions == 96  # 48 angles x [100, 800]
    assert t[0] == pytest.approx((100.0, 0.0)) and t[1] == pytest.approx((800.0, 0.0))
    up = t[2 * 12 + 1]  # angle 12 of 48 = 90 degrees, 800 counts
    assert up == pytest.approx((0.0, -800.0), abs=1e-9)  # screen y is down, so "up" is negative
    assert EnvConfig(num_angles=8).num_actions == 16  # the one-line change


def test_action_table_closed_loop():
    cfg = EnvConfig(action_mode="closed_loop", num_angles=8)
    t = cfg.action_targets()
    assert len(t) == 16
    assert max(math.hypot(*xy) for xy in t) == pytest.approx(cfg.hammer_reach)


def test_offset_offset_matches_dlearn():
    """Same arithmetic as dLearn.move_mouse_to_action: delta = new target - previous offset."""
    from agent.actions import OffsetTracker

    j = OffsetTracker()
    cfg = EnvConfig()
    t = cfg.action_targets()
    seq, deltas, cur = [1, 2 * 12 + 0, 2 * 24 + 1], [], (0.0, 0.0)
    for a in seq:
        deltas.append(j.delta_for(t[a], None))
        ref = (int(round(t[a][0] - cur[0])), int(round(t[a][1] - cur[1])))
        assert deltas[-1] == ref
        cur = (cur[0] + ref[0], cur[1] + ref[1])
    assert deltas[0] == (800, 0)


def test_offset_resync_fixes_drift():
    """In the mock the cursor caps at 2 units = 200 counts. After an 800-count push the tracked offset
    says 800 but the cursor is at 200; with resync the next delta is measured from the real spot."""
    from agent.actions import OffsetTracker

    j = OffsetTracker(resync=True, min_samples=3)
    j.ratios = [100.0, 100.0, 100.0]  # learned counts per unit
    j.offset = (800.0, 0.0)  # drifted
    fr = Frame(0, 0.0, 0, 0, 0, 0, 0, 0.5, -0.5, 2.0, 0.0, 0, 1, 0)  # real cursor: 2 units right
    assert j.delta_for((0.0, -100.0), fr) == (-200, -100)
    j2 = OffsetTracker()  # no resync: dLearn.py behaviour
    j2.offset = (800.0, 0.0)
    assert j2.delta_for((0.0, -100.0), fr) == (-800, -100)


def test_mouse_delta_flips_y_and_clips():
    cfg = EnvConfig(pixels_per_unit=100, mouse_gain=1.0, max_mouse_step=50)
    assert mouse_delta(0.1, 0.1, cfg) == (10, -10)  # up in the world = negative screen y
    assert mouse_delta(5.0, -5.0, cfg) == (50, 50)


def F(x=0.0, y=0.0, vx=0.0, vy=0.0):
    return Frame(0, 0.0, x, y, vx, vy, 0.0, 0.5, -0.5, 0.5, -0.5, 0, 1, 0)


def test_height_shaping_telescopes_and_cannot_be_farmed():
    cfg = EnvConfig(gamma=1.0, new_max_bonus=0.0, fall_threshold=100)
    s = RewardShaper(cfg)
    s.reset(F(y=0.0))
    total = sum(s.step(F(y=y)).reward for y in [1.0, 0.0, 1.0, 0.0])  # bouncing
    assert total == pytest.approx(0.0)


def test_new_max_bonus():
    cfg = EnvConfig(new_max_bonus=2.0)
    s = RewardShaper(cfg)
    s.reset(F(y=0.0))
    r1 = s.step(F(y=1.0))
    assert r1.max_bonus == pytest.approx(2.0)
    assert s.step(F(y=1.0)).max_bonus == 0.0  # no bonus for staying at the best


def airborne(x, y):
    return Frame(0, 0.0, x, y, 0.0, -5.0, 0.0, 0.5, -0.5, 0.5, -0.5, 0, 0, 0)  # touching nothing


def landed(x, y):
    return F(x, y)  # pot_contact = 1


def test_drop_over_obstacle_is_not_penalized_but_falling_back_is():
    # route: right along the ground, up a tree at x=2 (to y=4), over it, down its far side
    sec = Section(name="tree", start_pos=(0.0, 0.0), waypoints=[(2.0, 0.0), (2.0, 4.0), (3.0, 4.0), (4.0, 0.0)],
                  goal=Goal(center=(6.0, 0.0)))
    cfg = EnvConfig(fall_threshold=3.0, fall_penalty=5.0)
    sh = RewardShaper(cfg, sec)
    sh.reset(F(0.0, 0.0))
    # climb the tree
    for fr in [landed(1.0, 0.0), landed(2.0, 2.0), landed(2.2, 4.0), landed(3.0, 4.0)]:
        sh.track(fr)
    sh.step(F(3.0, 4.0))
    # jump off the far side and land at its foot: a 4-unit drop, but forward along the route
    for fr in [airborne(3.3, 4.3), airborne(3.8, 2.0), landed(4.0, 0.0)]:
        sh.track(fr)
    ri = sh.step(F(4.0, 0.0))
    assert ri.falls == 1 and ri.falls_penalized == 0
    assert ri.reward > 0  # progress went up, so the shaping pays for the drop
    # now fall straight back down the near side of a ledge: no forward progress -> penalized
    sh2 = RewardShaper(cfg, sec)
    sh2.reset(F(2.0, 3.8))
    for fr in [airborne(1.9, 4.0), airborne(1.9, 2.0), landed(1.9, 0.0)]:
        sh2.track(fr)
    ri2 = sh2.step(F(1.9, 0.0))
    assert ri2.falls == 1 and ri2.falls_penalized == 1 and ri2.reward < -5.0


def test_dying_never_beats_staying_alive():
    """Death is the worst outcome at every state, at any horizon: a death step pays <= -death_penalty,
    idling costs at most (1 - gamma) * Phi per step, and idling for any T steps returns more than dying."""
    sec = get_section("sections.json", "s01")
    cfg = EnvConfig()
    L = sec.route.length
    for frac in (0.0, 0.05, 0.3, 0.7, 0.99):
        p = frac * L
        x = sec.start_pos[0] + (sec.goal.center[0] - sec.start_pos[0]) * frac
        y = sec.start_pos[1] + (sec.goal.center[1] - sec.start_pos[1]) * frac
        sh = RewardShaper(cfg, sec)
        sh.reset(F(x, y))
        death = sh.step(F(x - 3.0, y), died=True)  # launched left, into the water, with or without a gain
        sh2 = RewardShaper(cfg, sec)
        sh2.reset(F(x, y))
        idle = sh2.step(F(x, y))
        assert death.reward <= -cfg.death_penalty + 1e-9
        assert death.reward < idle.reward <= 1e-9  # idling at a fixed point never pays and never costs much
        assert idle.reward >= -(1 - cfg.gamma) * cfg.progress_shaping * L - 1e-9
        for T in (1, 10, 300, 1000):  # discounted return of idling T steps vs dying on the first step
            idle_ret = sum(cfg.gamma ** t * idle.reward for t in range(T))
            assert idle_ret > death.reward
    # a death step that also gained progress is still paid no bonus
    sh = RewardShaper(cfg, sec)
    sh.reset(F(-44.3, -2.4))
    ri = sh.step(F(-40.0, -1.7), died=True)
    assert ri.max_bonus == 0.0 and ri.reward <= -cfg.death_penalty + 1e-9


def test_reaching_the_goal_is_not_a_potential_drop():
    sec = get_section("sections.json", "s01")
    cfg = EnvConfig()
    sh = RewardShaper(cfg, sec)
    sh.reset(F(*sec.goal.center))  # start next to the goal, then step "in" it
    ri = sh.step(F(*sec.goal.center), success=True)
    # only the tiny (gamma - 1) * Phi discount term, not a drop of the whole potential
    assert ri.reward >= cfg.success_bonus - (1 - cfg.gamma) * cfg.progress_shaping * sec.route.length - 1e-9


def test_fall_penalty_off_by_default():
    cfg = EnvConfig()
    assert cfg.fall_penalty == 0.0
    sh = RewardShaper(cfg)
    sh.reset(F(y=5.0))
    for fr in [airborne(0, 5.5), landed(0, 0.0)]:
        sh.track(fr)
    ri = sh.step(F(0, 0.0))
    assert ri.falls == 1 and ri.reward == pytest.approx(cfg.gamma * -5.0 - 0.0)  # only the lost progress


# ---------- sections ----------

def L_section(**goal):
    # route goes right 2, then up 2: length 4
    g = dict(center=(2.0, 2.0), radius=0.5, max_speed=0.5)
    g.update(goal)
    return Section(name="t", start_pos=(0.0, 0.0), waypoints=[(2.0, 0.0)], goal=Goal(**g))


def test_polyline_progress_follows_route():
    r = L_section().route
    assert r.length == pytest.approx(4.0)
    assert r.project((1.0, 0.3))[0] == pytest.approx(1.0)
    assert r.project((2.2, 1.0))[0] == pytest.approx(3.0)
    # straight-line distance to the goal would call (0, 2) close; along the route it's near the start
    s, seg, d = r.project((0.0, 2.0))
    assert s < 2.0 or seg == 1


def test_polyline_hint_blocks_snapping_far_ahead():
    # zig-zag: far segment 3 passes right above segment 0
    r = Polyline([(0, 0), (4, 0), (4, 1), (0, 1.2)])
    p = (1.0, 0.9)  # closest overall is the last segment
    assert r.project(p)[1] == 2
    assert r.project(p, hint=0)[1] in (0, 1)


def test_progress_shaping_cannot_be_farmed_and_success_pays():
    sec = L_section()
    cfg = EnvConfig(gamma=1.0, new_max_bonus=0.0, success_bonus=10.0, fall_threshold=100)
    sh = RewardShaper(cfg, sec)
    sh.reset(F(0.0, 0.0))
    back_and_forth = sum(sh.step(F(x, 0.0)).reward for x in [1.0, 0.0, 1.0, 0.0])
    assert back_and_forth == pytest.approx(0.0)
    assert sh.step(F(1.5, 0.0)).reward == pytest.approx(1.5)
    r = sh.step(F(2.0, 1.9), success=sec.in_goal(2.0, 1.9, 0.0, 0.0))
    assert r.success and r.reward > 10.0


def test_goal_ignores_speed_by_default_and_checks_it_when_set():
    sec = L_section(max_speed=None)  # the default: reaching the circle is enough
    assert Goal(center=(0.0, 0.0)).max_speed is None
    assert sec.in_goal(2.1, 2.0, 0.1, 0.0)
    assert sec.in_goal(2.1, 2.0, 30.0, -5.0)  # flying through counts
    assert not sec.in_goal(0.0, 0.0, 0.0, 0.0)  # outside the circle never does
    slow = L_section()  # max_speed = 0.5 set explicitly: the old "stop in the goal" rule
    assert slow.in_goal(2.1, 2.0, 0.1, 0.0) and not slow.in_goal(2.1, 2.0, 3.0, 0.0)


def test_success_at_speed_is_terminal_at_the_goal_potential():
    """Reaching the goal fast pays the success bonus, ends the episode, and is no potential drop."""
    sec = L_section(max_speed=None)
    cfg = EnvConfig(new_max_bonus=0.0, success_bonus=10.0, fall_threshold=100)
    sh = RewardShaper(cfg, sec)
    sh.reset(F(1.0, 0.0))
    fr = F(2.0, 1.9)
    ok = sec.in_goal(2.0, 1.9, 0.0, 9.0)  # moving at 9 units/s
    assert ok
    ri = sh.step(fr, success=ok)
    # shaping = gamma * Phi(goal) - Phi(start): positive progress, then plus the bonus
    assert ri.success and ri.reward == pytest.approx(cfg.gamma * 4.0 - 1.0 + 10.0)
    # and through the mock env: a section without max_speed ends on success while moving
    env = make_mock_env(seed=0, section="ledge1")
    assert env.section.goal.max_speed is None


def test_sections_json_has_no_speed_check_and_cli_flags(tmp_path):
    s = get_section("sections.json", "s01")
    assert s.goal.max_speed is None and s.in_goal(-0.7, 5.9, 4.0, 4.0)
    assert "max_speed" not in s.to_json()["goal"]
    from agent.curriculum import Curriculum, CurriculumConfig
    from agent.train import build_curriculum, main as _main  # noqa: F401
    import argparse

    pts = tmp_path / "path.txt"
    pts.write_text("0, 0\n1, 0\n2, 1\n")
    base = dict(points=str(pts), env="game", curriculum="none", stage_size=1, advance_threshold=0.7,
                advance_window=5, mix=0.2, seed=0, goal_radius=None, goal_max_speed=None)
    cur = build_curriculum(argparse.Namespace(**base))
    assert cur.full_section().goal.max_speed is None and cur.full_section().goal.radius == 2.0
    cur = build_curriculum(argparse.Namespace(**{**base, "goal_max_speed": 0.4, "goal_radius": 0.6}))
    g = cur.full_section().goal
    assert g.max_speed == 0.4 and g.radius == 0.6


def test_sections_json_roundtrip(tmp_path):
    p = str(tmp_path / "sections.json")
    save_sections(p, [L_section()])
    s = get_section(p, "t")
    assert s.start_slot == "t" and s.route.length == pytest.approx(4.0) and s.goal.radius == 0.5


# ---------- mock env ----------

def test_mock_env_runs_and_terminates():
    env = make_mock_env(seed=0)
    obs = env.reset()
    assert obs.shape == (env.obs_dim,)
    rng = np.random.default_rng(0)
    for _ in range(300):
        obs, r, term, trunc, info = env.step(int(rng.integers(env.num_actions)))
        assert np.all(np.isfinite(obs)) and math.isfinite(r)
        assert info["frames_held"] >= 1
        if term or trunc:
            break
    assert term or trunc


def test_mock_section_env_jitter_and_success():
    env = make_mock_env(EnvConfig(max_steps=100), seed=0, section="ledge1")
    starts = [env.reset() for _ in range(5)]
    assert not all(np.allclose(starts[0], o) for o in starts[1:])  # jittered starts differ
    # the start is at rest, so it is not counted as a success; random play sometimes succeeds
    rng = np.random.default_rng(1)
    outcomes = []
    for _ in range(40):
        env.reset()
        while True:
            _, _, term, trunc, info = env.step(int(rng.integers(env.num_actions)))
            if term or trunc:
                break
        outcomes.append(info["success"])
        if info["success"]:
            f = info["frame"]
            assert env.section.in_goal(f.pot_x, f.pot_y, f.pot_vx, f.pot_vy) and term
    assert any(outcomes)


class ScriptedBackend:
    """Backend that plays back a list of pot positions (one per frame)."""

    def __init__(self, path):
        self.path, self.n = path, 0

    def reset(self, spec):
        self.n = 0
        return self._fr()

    def step_frame(self, tx, ty):
        self.n += 1  # game time keeps running after the script ends; the pot just stays put
        return self._fr()

    def mouse_move(self, dx, dy):
        pass

    def wait_frame(self):
        return self.step_frame(0, 0)

    def _fr(self):
        x, y, contact = self.path[min(self.n, len(self.path) - 1)]
        return Frame(self.n, self.n * 0.02 + 1e-9, x, y, 0.0, 0.0 if contact else -5.0, 0.0, 0.5, -0.5, 0.5, -0.5,
                     0, contact, 0)

    def close(self):
        pass


def test_falls_and_going_left_never_end_an_episode():
    sec = Section(name="t", start_pos=(0.0, 10.0), goal=Goal(center=(20.0, 10.0)))
    # go far left (away from the goal), then fall 9 units. With the death checks off, nothing
    # but the step cap may end this.
    path = [(0.0 - 0.5 * i, 10.0, 1) for i in range(40)] + [(-20.0, 10.0 - 0.5 * i, 0) for i in range(18)]
    path += [(-20.0, 1.0, 1)] * 200
    cfg = EnvConfig(max_steps=80, stall_steps=None, start_jitter=0.0, hold_time_s=0.02,
                    death_below_start=None, death_behind_start=None)
    env = GOIEnv(ScriptedBackend(path), cfg, section=sec)
    env.reset()
    falls = 0
    for k in range(80):
        _, _, term, trunc, info = env.step(0)
        falls += info["falls"]
        assert not term
        if trunc:
            break
    assert k == 79 and trunc and not info["stalled"] and falls == 1  # only the step cap ended it


def _run(path, sec, **cfg_kw):
    cfg = EnvConfig(max_steps=len(path) + 5, stall_steps=None, start_jitter=0.0, hold_time_s=0.02, **cfg_kw)
    env = GOIEnv(ScriptedBackend(path), cfg, section=sec)
    env.reset()
    total = 0.0
    for k in range(len(path) + 5):
        _, r, term, trunc, info = env.step(0)
        total += r
        if term or trunc:
            return k, term, info, total
    raise AssertionError("episode didn't end")


def test_real_death_is_terminal_and_reset_waits_for_the_games_respawn(tmp_path, monkeypatch):
    cfg, mod, env = _fake_game(tmp_path, monkeypatch)
    env.reset()
    orig_tick = mod.tick
    calls = {"n": 0}

    def tick():
        calls["n"] += 1
        if calls["n"] == 3:
            mod.die()  # touches the water during the next macro-action
        orig_tick()

    mod.tick = tick
    _, r, term, trunc, info = env.step(0)
    assert term and info["died"] and r <= -cfg.death_penalty + 1.0
    mod.commands.clear()
    sent_while_dying = []
    orig_send = env.backend.commands.send
    env.backend.commands.send = lambda *a, **k: (sent_while_dying.append(mod.dying_frames), orig_send(*a, **k))[1]
    env.reset()
    assert sent_while_dying and all(d == 0 for d in sent_while_dying)  # teleported only after the game's reset
    _, _, term, _, info = env.step(0)
    assert not term  # the old death doesn't count against the new episode


def test_mock_water_death():
    b = MockBackend(EnvConfig())
    b.reset(start_x=-1.5)  # standing in the water
    fr = b.step_frame(0.8, -0.3)
    assert fr.deaths == 1 and fr.dying == 1
    for _ in range(60):
        fr = b.step_frame(0.8, -0.3)
    assert fr.dying == 0 and fr.pot_x > 1.0 and fr.deaths == 1  # the "game" respawned the player
    # through the env: an episode that starts at the water's edge ends as a death
    sec = Section(name="w", start_pos=(-1.5, 0.5), goal=Goal(center=(4.5, 1.7)))
    cfg = EnvConfig(start_jitter=0.0, settle_time_s=0.0)
    env = GOIEnv(MockBackend(cfg), cfg, section=sec)
    env.reset()
    _, _, term, _, info = env.step(0)
    assert term and info["died"]


def test_death_below_start_is_terminal_with_penalty():
    sec = Section(name="t", start_pos=(0.0, 10.0), goal=Goal(center=(20.0, 10.0)))
    path = [(0.0, 10.0, 1)] * 3 + [(0.0, 10.0 - 0.5 * i, 0) for i in range(1, 12)] + [(0.0, 4.0, 1)] * 5
    k, term, info, total = _run(path, sec, death_penalty=10.0, death_below_start=3.0)
    assert term and info["died"] and not info["success"]
    assert info["frame"].pot_y < 10.0 - 3.0
    assert total < -10.0 + 4.0  # death penalty, and no refund of the unmade progress


def test_death_behind_start_follows_route_direction():
    # route heads LEFT from the start, so moving left is progress and moving right is "behind"
    sec = Section(name="t", start_pos=(0.0, 0.0), waypoints=[(-10.0, 0.0)], goal=Goal(center=(-10.0, 10.0)))
    left = [(-0.5 * i, 0.0, 1) for i in range(12)] + [(-6.0, 0.0, 1)] * 5
    k, term, info, _ = _run(left, sec, death_behind_start=3.0)
    assert not term  # 6 units left: fine, it's the way the route goes
    right = [(0.5 * i, 0.0, 1) for i in range(12)]
    k, term, info, _ = _run(right, sec, death_behind_start=3.0)
    assert term and info["died"] and info["frame"].pot_x > 3.0


def test_drop_over_obstacle_is_not_death():
    # up a 4-unit tree and down its far side: ends level with the start, so no death
    sec = Section(name="tree", start_pos=(0.0, 0.0), waypoints=[(2.0, 0.0), (2.0, 4.0), (4.0, 0.0)],
                  goal=Goal(center=(8.0, 0.0)))
    path = ([(0.5 * i, 0.0, 1) for i in range(5)] + [(2.0, 1.0 * i, 1) for i in range(5)]
            + [(2.0 + 0.4 * i, 4.0 - 0.8 * i, 0) for i in range(1, 6)] + [(4.0, 0.0, 1)] * 5)
    k, term, info, _ = _run(path, sec, death_below_start=3.0, death_behind_start=3.0)
    assert not term and not info["died"]


def test_stall_truncates_without_terminating():
    sec = Section(name="t", start_pos=(0.0, 0.0), goal=Goal(center=(20.0, 0.0)))
    cfg = EnvConfig(max_steps=1000, stall_steps=5, start_jitter=0.0, hold_time_s=0.02)
    env = GOIEnv(ScriptedBackend([(0.0, 0.0, 1)]), cfg, section=sec)
    env.reset()
    for k in range(10):
        _, _, term, trunc, info = env.step(0)
        if trunc:
            break
    assert k == 4 and trunc and not term and info["stalled"]


def test_waypoints_insert_in_route_order(tmp_path):
    p = str(tmp_path / "s.json")
    save_sections(p, [Section(name="s01", start_pos=(-44.3, -2.4), goal=Goal(center=(-0.7, 5.9)))])
    add_waypoint(p, "s01", (-20.0, 3.0))
    add_waypoint(p, "s01", (-35.0, 0.0))  # added second, belongs first
    add_waypoint(p, "s01", (-50.0, 1.0), append=True)  # forced to the end
    assert get_section(p, "s01").waypoints == [(-35.0, 0.0), (-20.0, 3.0), (-50.0, 1.0)]
    remove_waypoint(p, "s01", 3)
    assert get_section(p, "s01").waypoints == [(-35.0, 0.0), (-20.0, 3.0)]
    remove_waypoint(p, "s01", None)
    assert get_section(p, "s01").waypoints == []


def test_left_detour_scores_by_route_not_direction():
    """With a waypoint to the left, moving left toward it is progress; without one it isn't."""
    straight = Section(name="a", start_pos=(-44.3, -2.4), goal=Goal(center=(-0.7, 5.9)))
    detour = Section(name="b", start_pos=(-44.3, -2.4), waypoints=[(-52.0, -2.0), (-52.0, 6.0)],
                     goal=Goal(center=(-0.7, 5.9)))
    cfg = EnvConfig(gamma=1.0, new_max_bonus=0.0)
    # straight route: having made some progress, moving left gives it back (negative)
    sh = RewardShaper(cfg, straight)
    sh.reset(F(-40.0, -1.6))
    assert sh.step(F(-44.0, -2.4)).reward < 0
    # ...and behind the start there is no progress to lose: moving further left scores 0
    sh.reset(F(-44.3, -2.4))
    assert sh.step(F(-48.0, -2.2)).reward == pytest.approx(0.0)
    # with a waypoint to the left, the same move is progress (positive)
    sh = RewardShaper(cfg, detour)
    sh.reset(F(-44.3, -2.4))
    assert sh.step(F(-48.0, -2.2)).reward > 0


def test_mock_hammer_planting_lifts_pot():
    cfg = EnvConfig()
    b = MockBackend(cfg)
    fr = b.reset(start_x=1.0)
    y0 = fr.pot_y
    for _ in range(20):  # put the hammer straight down into the ground ...
        fr = b.step_frame(0.0, -0.6)
    assert fr.hammer_contact == 1
    for _ in range(20):  # ... and push on it
        fr = b.step_frame(0.0, -2.0)
    assert fr.pot_y > y0 + 1.0


# ---------- game backend against a fake mod ----------

class FakeMod:
    """Plays the mod's side of the files: answers commands and writes frames."""

    def __init__(self, io_dir):
        self.state = os.path.join(io_dir, "state.txt")
        self.command = os.path.join(io_dir, "command.txt")
        self.n, self.ack, self.target = 0, 0, [0.0, 0.0]
        self.t, self.paused, self.pause_at, self.resume_at = 0.0, 0, None, None  # paused: the mod's 0..3 code
        self.slots = {"default"}  # slots the fake mod "has"
        self.resetat_ok = True
        self.commands, self.ok = [], 1
        self.deaths, self.dying_frames = 0, 0

    def die(self):
        self.deaths += 1
        self.dying_frames = 50

    def tick(self):
        if os.path.exists(self.command):
            parts = open(self.command).read().strip().split(",")
            seq = int(parts[0])
            if seq != self.ack:
                self.ack = seq
                self.commands.append(parts[1:])
                cmd = parts[1]
                if cmd == "save":
                    self.slots.add(parts[2])
                    self.ok = 1
                elif cmd == "reset":
                    self.ok = int(parts[2] in self.slots)
                elif cmd == "resetat":
                    self.ok = int(self.resetat_ok)
                else:
                    self.ok = 1
        self.n += 1
        if self.pause_at is not None and self.n == self.pause_at:
            self.paused = self.pause_code if hasattr(self, "pause_code") else 1
        if self.resume_at is not None and self.n == self.resume_at:
            self.paused = 0
        with open(self.state, "w", newline="") as f:
            ok = self.ok
            if not self.paused:
                self.t += 0.02  # paused = timeScale 0: frames keep coming, game time stands still
            t = self.t
            if self.dying_frames:
                self.dying_frames -= 1
            f.write(f"v5,{self.n},{t},0,{t},0,0,0,0.5,-0.5,{self.target[0]},{self.target[1]},0,1,{self.ack},{ok},"
                    f"{int(self.paused)},{self.deaths},{int(self.dying_frames > 0)}\n")


class FakeMouse:
    def __init__(self, mod, ppu):
        self.mod, self.ppu, self.moves = mod, ppu, []

    def move(self, dx, dy):
        self.moves.append((dx, dy))
        self.mod.target[0] += dx / self.ppu
        self.mod.target[1] -= dy / self.ppu


def test_game_backend_with_fake_mod(tmp_path, monkeypatch):
    cfg = EnvConfig(io_dir=str(tmp_path), settle_time_s=0.05, hold_time_s=0.1, action_mode="closed_loop", num_angles=8)
    mod = FakeMod(str(tmp_path))
    mouse = FakeMouse(mod, cfg.pixels_per_unit)
    backend = GameBackend(cfg, mouse=mouse)
    # Every time Python polls, the fake mod advances one frame.
    orig = StateFileReader.read_latest

    def read_and_tick(self):
        mod.tick()
        return orig(self)

    monkeypatch.setattr(StateFileReader, "read_latest", read_and_tick)
    env = GOIEnv(backend, cfg)
    env.reset()
    for _ in range(6):
        obs, r, term, trunc, info = env.step(0)  # target (1.0, 0.0)
    # closed-loop mouse control converged on the action's target
    assert mod.target[0] == pytest.approx(cfg.action_targets()[0][0], abs=0.05)
    assert mod.target[1] == pytest.approx(0.0, abs=0.05)
    cmd = open(mod.command).read()
    assert ",reset,default," in cmd  # reset carries the start jitter offset


def test_offset_mode_sends_one_delta_per_action(tmp_path, monkeypatch):
    cfg = EnvConfig(io_dir=str(tmp_path), settle_time_s=0.05, hold_time_s=0.1)
    mod = FakeMod(str(tmp_path))
    mouse = FakeMouse(mod, 60.0)
    backend = GameBackend(cfg, mouse=mouse)
    orig = StateFileReader.read_latest
    monkeypatch.setattr(StateFileReader, "read_latest", lambda self: (mod.tick(), orig(self))[1])
    env = GOIEnv(backend, cfg)
    env.reset()
    assert mouse.moves == []  # settling doesn't touch the mouse in offset mode
    env.step(1)  # 800 counts right
    env.step(0)  # 100 counts right
    env.step(2 * 12 + 1)  # 800 counts up
    assert mouse.moves == [(800, 0), (-700, 0), (-100, -800)]
    # a pause at the start of an action delays the delta instead of dropping it
    mod.paused = True
    calls = {"n": 0}
    orig_tick = mod.tick

    def tick():
        calls["n"] += 1
        if calls["n"] == 30:
            mod.paused = False
        orig_tick()

    mod.tick = tick
    env.frame = backend.wait_frame()
    env.step(0)
    assert mouse.moves[-1] == (100, 800) and calls["n"] >= 30


def test_game_backend_sends_no_input_while_paused(tmp_path, monkeypatch):
    cfg = EnvConfig(io_dir=str(tmp_path), settle_time_s=0.05, hold_time_s=0.1, action_mode="closed_loop")
    mod = FakeMod(str(tmp_path))
    mouse = FakeMouse(mod, cfg.pixels_per_unit)
    backend = GameBackend(cfg, mouse=mouse)
    orig = StateFileReader.read_latest
    moves_while_paused = []

    def read_and_tick(self):
        if mod.paused:
            moves_while_paused.append(len(mouse.moves))
        mod.tick()
        return orig(self)

    monkeypatch.setattr(StateFileReader, "read_latest", read_and_tick)
    env = GOIEnv(backend, cfg)
    env.reset()
    mod.pause_at, mod.resume_at = mod.n + 3, mod.n + 300  # pause mid-step for ~300 frames
    t0 = env.frame.time
    env.step(0)
    assert len(set(moves_while_paused)) == 1  # mouse count didn't change during the pause
    assert len(moves_while_paused) > 200
    assert env.frame.time - t0 == pytest.approx(cfg.hold_time_s, abs=0.03)  # hold measured in game time


def test_game_menu_pause_blocks_input_and_resumes(tmp_path, monkeypatch, capsys):
    """The mod reports the game's Escape menu as paused = 3: no mouse input, the step waits, then goes on."""
    cfg = EnvConfig(io_dir=str(tmp_path), settle_time_s=0.05, hold_time_s=0.1)
    mod = FakeMod(str(tmp_path))
    mouse = FakeMouse(mod, 60.0)
    backend = GameBackend(cfg, mouse=mouse)
    orig = StateFileReader.read_latest
    during = []

    def read_and_tick(self):
        if mod.paused:
            during.append(len(mouse.moves))
        mod.tick()
        return orig(self)

    monkeypatch.setattr(StateFileReader, "read_latest", read_and_tick)
    env = GOIEnv(backend, cfg)
    env.reset()
    env.step(1)
    # menu opens just as the next action starts, and again in the middle of the one after
    mod.pause_code, mod.paused, mod.resume_at = 3, 3, mod.n + 100
    env.frame = backend.wait_frame()
    env.step(0)
    assert mouse.moves[-1] == (-700, 0)  # the delta was delayed, not lost
    mod.pause_at, mod.resume_at = mod.n + 2, mod.n + 150
    t0 = env.frame.time
    env.step(1)
    assert len(mouse.moves) == 3
    assert len(set(during)) == 2 and len(during) > 200  # no input while the menu was open
    assert env.frame.time - t0 == pytest.approx(cfg.hold_time_s, abs=0.03)  # game time stood still
    out = capsys.readouterr().out
    assert "[agent] paused (game menu open (Escape)), sending no input" in out and "[agent] resumed" in out


class EdgeMouse:
    """Fake mouse on a 1920x1080 window with a cursor that stops at the screen edge."""

    def __init__(self):
        self.pos, self.moves, self.sets = [960, 540], [], []

    def window_rect(self):
        return 0, 0, 1920, 1080

    def cursor_pos(self):
        return tuple(self.pos)

    def set_cursor_pos(self, x, y):
        self.sets.append((x, y))
        self.pos = [x, y]

    def move(self, dx, dy):
        self.moves.append((dx, dy))
        self.pos = [min(1919, max(0, self.pos[0] + dx)), min(1079, max(0, self.pos[1] + dy))]


def test_cursor_guard_modes():
    from agent.actions import CursorGuard

    # off: never touches the cursor, but counts how often it was close to an edge
    m = EdgeMouse()
    g = CursorGuard(m, "off")
    g.on_reset()
    for _ in range(3):
        g.before_move(0, -800)
        m.move(0, -800)  # 540 px up from the center hits the top edge
        g.before_move(0, 800)
        m.move(0, 800)
    assert m.sets == [] and g.near_edge >= 3 and "near a screen edge" in g.summary()
    # episode: recenters at reset only
    m = EdgeMouse()
    m.pos = [1900, 20]
    g = CursorGuard(m, "episode")
    g.on_reset()
    assert m.sets == [(960, 540)]
    g.before_move(0, -800)
    assert len(m.sets) == 1
    # edge: also recenters before a move that runs into an edge, but not when the move is safe
    m = EdgeMouse()
    g = CursorGuard(m, "edge", margin=100)
    g.before_move(100, 0)
    assert m.sets == []
    m.pos = [1800, 540]
    g.before_move(100, 0)
    assert m.sets == [(960, 540)]
    m.pos = [1800, 540]
    g.before_move(-100, 0)  # moving away from the edge it is near: no jump needed
    assert len(m.sets) == 1
    # a mouse without cursor support (the test fakes) is left alone
    g = CursorGuard(FakeMouse(FakeMod.__new__(FakeMod), 60.0), "edge")
    g.before_move(5, 5)
    g.on_reset()
    assert not g.available and g.moves == 0


def test_game_backend_recenters_at_reset_and_counts(tmp_path, monkeypatch):
    cfg = EnvConfig(io_dir=str(tmp_path), settle_time_s=0.05, hold_time_s=0.1, recenter_cursor="edge", edge_margin_px=300)
    mod = FakeMod(str(tmp_path))
    mouse = EdgeMouse()
    inner = FakeMouse(mod, 60.0)
    mouse.move = lambda dx, dy: (EdgeMouse.move(mouse, dx, dy), inner.move(dx, dy))[0]
    backend = GameBackend(cfg, mouse=mouse)
    orig = StateFileReader.read_latest
    monkeypatch.setattr(StateFileReader, "read_latest", lambda self: (mod.tick(), orig(self))[1])
    env = GOIEnv(backend, cfg)
    env.reset()
    assert mouse.sets == [(960, 540)]  # recentered once, during the reset
    for a in (1, 49, 1, 49):
        env.step(a)  # 800 counts right, then left, ... (each delta is relative to the last target)
    assert backend.cursor.recenters >= 2  # edge mode kept the cursor off the screen edges
    assert 0 <= mouse.pos[0] <= 1919 and backend.cursor.moves == 4


def _line_points(n=11):
    return [(float(i), 0.5 * i) for i in range(n)]


def test_default_is_every_episode_from_point_zero_to_the_final_point():
    from agent.curriculum import Curriculum, CurriculumConfig, MODES

    assert "reverse" not in MODES and CurriculumConfig().mode == "none"
    cur = Curriculum(_line_points(11))
    assert cur.n_stages == 1 and cur.pool() == ([0], [0], 10)
    for _ in range(20):
        sec, meta = cur.sample()
        assert meta["start_index"] == 0 and meta["goal_index"] == 10 and sec.goal.center == (10.0, 5.0)
        assert sec.progress_offset == 0.0 and sec.start_pos == (0.0, 0.0)
    assert not cur.record(True) or cur.stage == 0  # nothing to advance to
    with pytest.raises(ValueError):
        Curriculum(_line_points(11), CurriculumConfig(mode="reverse"))
    with pytest.raises(ValueError):
        cur.section(5, 5)


def test_forward_curriculum_pools_mix_and_advance_rule():
    from agent.curriculum import Curriculum, CurriculumConfig

    cfg = CurriculumConfig(mode="forward", stage_size=3, window=5, threshold=0.8, mix=0.2)
    cur = Curriculum(_line_points(11), cfg, seed=1)
    assert cur.n_stages == 4  # 10 start points / 3 per stage
    assert cur.pool(0) == ([0, 1, 2], [0, 1, 2], 3)  # first stage: only the first stretch, goal 3 points out
    assert cur.pool(1) == ([0, 1, 2, 3, 4, 5], [3, 4, 5], 6)
    assert cur.pool(3)[2] == 10  # the goal reaches the final point
    sec, meta = cur.sample()
    assert meta["goal_index"] == 3 and sec.goal.center == (3.0, 1.5)
    cur.stage = 1
    seen = {0: set(), 1: set()}
    for _ in range(2000):
        sec, meta = cur.sample()
        assert meta["goal_index"] == 6 and sec.progress_offset == pytest.approx(cur.cum[meta["start_index"]])
        seen[meta["from_frontier"]].add(meta["start_index"])
    assert seen[1] == {3, 4, 5} and seen[0] == {0, 1, 2}
    share = np.mean([cur.sample()[1]["from_frontier"] == 0 for _ in range(2000)])
    assert 0.15 < share < 0.25  # about 20% from earlier stages
    cur.stage = 0
    # mixed-in (non-frontier) episodes never count, and the window must fill before it can advance
    assert not cur.record(True, from_frontier=False)
    for _ in range(4):
        assert not cur.record(True)
    assert cur.stage == 0 and cur.rate() == 1.0
    assert cur.record(True) and cur.stage == 1 and cur.rate() is None  # 5/5 >= 0.8: advance, window resets
    for ok in (True, True, False, False, True):  # 3/5 = 0.6: below the threshold, so it stays
        assert not cur.record(ok)
    assert cur.stage == 1 and cur.rate() == pytest.approx(0.6) and cur.last_rate == pytest.approx(0.6)
    cur.stage = 3  # the last stage never advances further
    for _ in range(10):
        cur.record(True)
    assert cur.stage == 3 and cur.done


def test_curriculum_state_roundtrip_and_mismatch():
    from agent.curriculum import Curriculum, CurriculumConfig

    cfg = CurriculumConfig(mode="forward", stage_size=3, window=3, threshold=0.6)
    a = Curriculum(_line_points(11), cfg, seed=3)
    for _ in range(3):
        a.record(True)
    a.record(False)
    state = a.state_dict()
    b = Curriculum(_line_points(11), cfg, seed=99)
    b.load_state_dict(state)
    assert b.stage == a.stage and list(b.history) == list(a.history) and b.stage_eps == a.stage_eps
    assert [a.sample()[1]["start_index"] for _ in range(10)] == [b.sample()[1]["start_index"] for _ in range(10)]
    with pytest.raises(ValueError):
        Curriculum(_line_points(12), cfg).load_state_dict(state)  # different points file


def test_load_points_json_and_csv(tmp_path):
    from agent.curriculum import load_points

    j = tmp_path / "p.json"
    j.write_text('{"points": [[0, 0], [1.5, 2]], "goal_radius": 0.8}')
    assert load_points(str(j)) == ([(0.0, 0.0), (1.5, 2.0)], {"goal_radius": 0.8})
    c = tmp_path / "p.csv"
    c.write_text("x,y\n0,0\n1, 2\n3,4\n")
    assert load_points(str(c))[0] == [(0.0, 0.0), (1.0, 2.0), (3.0, 4.0)]
    j.write_text("[[0, 0]]")
    with pytest.raises(ValueError):
        load_points(str(j))


def test_path_txt_formats_and_errors(tmp_path, capsys):
    from agent.curriculum import describe_points, load_points, parse_points_text

    want = [(-44.3, -2.4), (-40.1, -1.8), (-0.7, 5.9)]
    variants = [
        "-44.3, -2.4\n-40.1, -1.8\n-0.7, 5.9\n",  # plain
        "x, y\n\n# the route\n-44.3 -2.4\n-40.1 -1.8\n\n-0.7 5.9\n",  # header, blank, comment, spaces
        "(-44.3, -2.4),\n(-40.1, -1.8),\n(-0.7, 5.9),\n",  # parentheses and trailing commas
        "-44.3\t-2.4\r\n-40.1\t-1.8\r\n-0.7\t5.9\r\n",  # tabs and Windows line ends
        "-44.3;-2.4\n-40.1; -1.8\n-0.7;5.9",  # semicolons, no final newline
        "1: -44.3, -2.4\n2: -40.1, -1.8\n3: -0.7, 5.9\n",  # numbered lines
        "x=-44.3 y=-2.4\nx=-40.1 y=-1.8\nx=-0.7 y=5.9\n",  # labelled
        "[[-44.3, -2.4], [-40.1, -1.8], [-0.7, 5.9]]",  # a JSON list, one line
        "[-44.3, -2.4]\n[-40.1, -1.8]\n[-0.7, 5.9]\n",  # one bracket pair per line
        "(-44.3, -2.4) (-40.1, -1.8) (-0.7, 5.9)",  # all on one line
        "\u2212 44.3".replace(" ", "") + ", -2.4  # start\n-40.1, -1.8 // next\n-0.7, 5.9\n",  # unicode minus, comments
        "\ufeff-44.3, -2.4\n-40.1, -1.8\n-0.7, 5.9\n",  # byte order mark
    ]
    for i, text in enumerate(variants):
        assert parse_points_text(text) == want, (i, text)
    f = tmp_path / "path.txt"
    f.write_text("x,y\n-44.3, -2.4\n-44.3, -2.4\n-0.7, 5.9\n", encoding="utf-8")
    pts, _ = load_points(str(f))
    assert pts == [(-44.3, -2.4), (-0.7, 5.9)] and "dropped 1" in capsys.readouterr().out  # repeated line dropped
    assert describe_points(_line_points(20)) == (
        "20 points: (0.00, 0.00), (1.00, 0.50), (2.00, 1.00), ..., (17.00, 8.50), (18.00, 9.00), (19.00, 9.50)")
    # errors name the file and line
    for bad, line in (("1, 2\nfoo\n3, 4\n", 2), ("1, 2\n3\n4, 5\n", 2), ("1, 2\n3, 4, 5, 6\n", 2), ("1; 2\n3, a\n", 2)):
        with pytest.raises(ValueError, match=f"path.txt line {line}:"):
            parse_points_text(bad, "path.txt")
    f.write_text("only, one\n1, 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="at least 2"):
        load_points(str(f))


def test_train_defaults_to_path_txt_for_the_game(tmp_path, monkeypatch, capsys):
    import agent.train as T

    (tmp_path / "path.txt").write_text("# SAMPLE\n0, 0\n1, 1\n2, 2.5\n")
    monkeypatch.chdir(tmp_path)
    seen = {}

    class Stop(Exception):
        pass

    def fake_make_env(args, section="from-args"):
        seen["points"], seen["run_dir"], seen["section"] = args.points, args.run_dir, section
        raise Stop

    monkeypatch.setattr(T, "make_env", fake_make_env)
    with pytest.raises(Stop):
        T.main(["--env", "game"])
    assert seen["points"] == "path.txt" and seen["run_dir"].endswith("path") and seen["section"].goal.center == (2.0, 2.5)
    assert "Read 3 points: (0.00, 0.00), (1.00, 1.00), (2.00, 2.50) from path.txt" in capsys.readouterr().out
    # --section keeps the old one-section behaviour even when path.txt exists
    with pytest.raises(Stop):
        T.main(["--env", "game", "--section", "s01", "--sections", str(tmp_path / "none.json")])
    assert seen["points"] is None
    # a bad line stops with a clear message
    (tmp_path / "path.txt").write_text("0, 0\nnonsense 3\n")
    with pytest.raises(SystemExit, match="line 2"):
        T.main(["--env", "game"])
    # the mock never picks path.txt up by itself
    (tmp_path / "path.txt").write_text("0, 0\n1, 1\n")
    with pytest.raises(Stop):
        T.main(["--env", "mock", "--section", "ledge1"])
    assert seen["points"] is None


def test_curriculum_progress_is_global_so_potential_matches_across_starts():
    """The same physical spot has the same potential whichever point the episode started at."""
    from agent.curriculum import Curriculum, CurriculumConfig

    cur = Curriculum(_line_points(11), CurriculumConfig(stage_size=3))
    cfg = EnvConfig()
    phis = []
    for start in (2, 6):
        sh = RewardShaper(cfg, cur.section(start, 10))
        sh.reset(F(*cur.points[start]))
        for k in range(start, 8):  # walk along the route so the segment hint follows
            sh.measure(F(*cur.points[k]))
        phis.append(sh.phi(sh.measure(F(7.0, 3.5))[0]))
    assert phis[0] == pytest.approx(phis[1])
    # death still never beats idling, and success ends at the global goal potential
    sh = RewardShaper(cfg, cur.section(6, 10))
    sh.reset(F(*cur.points[6]))
    assert sh.step(F(5.0, 2.5), died=True).reward <= -cfg.death_penalty + 1e-9
    sh = RewardShaper(cfg, cur.section(6, 10))
    sh.reset(F(9.8, 4.9))
    ri = sh.step(F(10.0, 5.0), success=True)
    assert ri.reward > cfg.success_bonus - 1.0


def test_train_with_curriculum_logs_stage_and_resumes(tmp_path):
    from agent.train import main
    import csv

    run = str(tmp_path / "run")
    args = ["--env", "mock", "--points", "mock", "--curriculum", "forward", "--stage-size", "3", "--advance-window", "3",
            "--advance-threshold", "0.1", "--steps", "1500", "--run-dir", run, "--no-transitions", "--print-every", "1000"]
    main(args)
    rows = list(csv.DictReader(open(os.path.join(run, "episodes.csv"))))
    assert rows and {"stage", "start_index", "goal_index", "stage_success_rate", "from_frontier"} <= set(rows[0])
    stages = [int(r["stage"]) for r in rows]
    assert stages[0] == 1 and max(stages) > 1  # a low threshold advanced the stage
    assert all(0 <= int(r["start_index"]) < int(r["goal_index"]) <= 12 for r in rows)
    import torch

    stage_saved = torch.load(os.path.join(run, "latest.pt"), weights_only=False)["extra"]["curriculum"]["stage"]
    assert stage_saved == max(stages) - 1 or stage_saved >= max(stages) - 1
    main(args + ["--resume"])  # continues at the saved stage
    rows2 = list(csv.DictReader(open(os.path.join(run, "episodes.csv"))))
    assert len(rows2) > len(rows) and int(rows2[len(rows)]["stage"]) >= max(stages)


def _fake_game(tmp_path, monkeypatch):
    cfg = EnvConfig(io_dir=str(tmp_path), settle_time_s=0.05, start_jitter=0.05)
    mod = FakeMod(str(tmp_path))
    backend = GameBackend(cfg, mouse=FakeMouse(mod, cfg.pixels_per_unit))
    orig = StateFileReader.read_latest
    monkeypatch.setattr(StateFileReader, "read_latest", lambda self: (mod.tick(), orig(self))[1])
    sec = Section(name="s01", start_pos=(-44.3, -2.4), goal=Goal(center=(-0.7, 5.9)))
    return cfg, mod, GOIEnv(backend, cfg, section=sec)


def test_reset_falls_back_to_resetat_with_jitter(tmp_path, monkeypatch):
    cfg, mod, env = _fake_game(tmp_path, monkeypatch)
    env.reset()
    env.reset()
    names = [c[0] for c in mod.commands]
    assert names == ["reset", "resetat", "resetat"]  # slot tried once, then remembered as missing
    ra = [c for c in mod.commands if c[0] == "resetat"]
    assert float(ra[0][1]) == pytest.approx(-44.3) and float(ra[0][2]) == pytest.approx(-2.4)
    jit = [(float(c[3]), float(c[4])) for c in ra]
    assert all(abs(v) <= cfg.start_jitter for xy in jit for v in xy) and jit[0] != jit[1]


def test_saved_slot_overrides_resetat(tmp_path, monkeypatch):
    cfg, mod, env = _fake_game(tmp_path, monkeypatch)
    mod.slots.add("s01")  # as if save-start had been run
    env.reset()
    assert [c[0] for c in mod.commands] == ["reset"]


def test_resetat_failure_is_reported(tmp_path, monkeypatch):
    cfg, mod, env = _fake_game(tmp_path, monkeypatch)
    mod.resetat_ok = False
    with pytest.raises(RuntimeError, match="clear of terrain"):
        env.reset()


# ---------- DQN ----------

def test_replay_buffer_wraps_and_saves(tmp_path):
    b = ReplayBuffer(3, capacity=5)
    for i in range(8):
        b.add(np.full(3, i), i % 2, float(i), np.full(3, i + 1), i == 7)
    assert len(b) == 5
    o, a, r, o2, d = b.sample(16)
    assert o.shape == (16, 3) and set(r).issubset({3.0, 4.0, 5.0, 6.0, 7.0})
    b.save(str(tmp_path / "buf.npz"))
    b2 = ReplayBuffer(3, capacity=5)
    b2.load(str(tmp_path / "buf.npz"))
    assert len(b2) == 5 and b2.idx == b.idx


def test_dqn_learns_a_bandit():
    """One state, 4 actions, action 2 pays 1. Q should rank action 2 highest."""
    cfg = DQNConfig(batch_size=32, learning_starts=32, eps_decay_steps=200, target_update_every=50, lr=1e-2)
    agent = DQNAgent(2, 4, cfg, device="cpu")
    s = np.zeros(2, dtype=np.float32)
    for _ in range(600):
        a = agent.act(s)
        agent.observe(s, a, 1.0 if a == 2 else 0.0, s, True)
    assert agent.act(s, greedy=True) == 2


def test_checkpoint_roundtrip(tmp_path):
    cfg = DQNConfig(learning_starts=10, batch_size=8)
    a1 = DQNAgent(7, 16, cfg, device="cpu")
    s = np.random.default_rng(0).normal(size=7).astype(np.float32)
    for _ in range(20):
        a1.observe(s, 3, 1.0, s, False)
    p = str(tmp_path / "ck.pt")
    a1.save(p, {"episode": 4}, with_buffer=True)
    a2 = DQNAgent(7, 16, cfg, device="cpu")
    extra = a2.load(p, with_buffer=True)
    assert extra["episode"] == 4 and a2.steps == 20 and len(a2.buffer) == 20
    np.testing.assert_allclose(a1.q_values(s), a2.q_values(s), rtol=1e-6)
    with pytest.raises(ValueError):
        DQNAgent(11, 16, cfg, device="cpu").load(p)


def test_train_smoke(tmp_path):
    from agent.train import main

    run = str(tmp_path / "run")
    main(["--env", "mock", "--steps", "300", "--learning-starts", "100", "--run-dir", run, "--eval-every", "0"])
    for f in ["latest.pt", "episodes.csv", "transitions.csv", "config.json"]:
        assert os.path.exists(os.path.join(run, f))


def test_train_smoke_section(tmp_path):
    from agent.train import main

    run = str(tmp_path / "run")
    main(["--env", "mock", "--section", "ledge2", "--steps", "300", "--learning-starts", "100",
          "--run-dir", run, "--eval-every", "0"])
    header = open(os.path.join(run, "episodes.csv")).readline()
    assert "success" in header and "best_progress" in header


def test_ctrl_c_saves_and_resume_continues(tmp_path, monkeypatch):
    from agent import train as T

    run = str(tmp_path / "run")
    calls = {"n": 0}
    orig_step = T.GOIEnv.step

    def step_then_interrupt(self, a):
        calls["n"] += 1
        if calls["n"] == 250:
            raise KeyboardInterrupt
        return orig_step(self, a)

    monkeypatch.setattr(T.GOIEnv, "step", step_then_interrupt)
    T.main(["--env", "mock", "--section", "ledge1", "--steps", "1000", "--learning-starts", "50",
            "--run-dir", run, "--eval-every", "0"])
    monkeypatch.setattr(T.GOIEnv, "step", orig_step)
    assert os.path.exists(os.path.join(run, "latest.pt"))
    assert os.path.exists(os.path.join(run, "latest_buffer.npz"))
    assert not any(f.endswith(".tmp") for f in os.listdir(run))

    agent = DQNAgent(7, EnvConfig().num_actions, DQNConfig(), device="cpu")
    extra = agent.load(os.path.join(run, "latest.pt"), with_buffer=True)
    assert agent.steps == 249 and len(agent.buffer) == 249 and extra["episode"] >= 1

    # --resume with no value picks up <run-dir>/latest.pt and adds --steps more
    T.main(["--env", "mock", "--section", "ledge1", "--steps", "100", "--resume", "--run-dir", run,
            "--eval-every", "0"])
    agent.load(os.path.join(run, "latest.pt"), with_buffer=True)
    assert agent.steps == 349 and len(agent.buffer) == 349


def test_repo_sections_file_loads():
    from agent.sections import load_sections

    path = os.path.join(os.path.dirname(__file__), "..", "sections.json")
    secs = load_sections(path)
    assert [s.name for s in secs][:2] == ["s01", "s02"]
    assert secs[0].goal.center == pytest.approx((-0.7, 5.9))
    assert secs[1].start_pos == pytest.approx((-0.7, 5.9))


def test_default_run_starts_at_point_zero_in_its_own_run_dir(tmp_path, monkeypatch):
    """With a points file the default is: every episode starts at point 0 and aims for the final point."""
    import csv
    import torch
    from agent.train import main

    monkeypatch.chdir(tmp_path)
    main(["--env", "mock", "--points", "mock", "--steps", "800", "--no-transitions", "--print-every", "1000"])
    main(["--env", "mock", "--from-start", "--steps", "100", "--no-transitions", "--print-every", "1000",
          "--run-dir", str(tmp_path / "old_flag")])  # the old flag still works and means the same
    run = tmp_path / "runs" / "mock"  # named after the points file
    rows = list(csv.DictReader(open(run / "episodes.csv")))
    assert rows and {r["start_index"] for r in rows} == {"0"} and {r["goal_index"] for r in rows} == {"12"}
    assert {r["stage"] for r in rows} == {"1"} and {r["n_stages"] for r in rows} == {"1"}
    assert {r["advanced"] for r in rows} == {"0"} and float(rows[0]["route_length"]) > 20.0  # the whole route
    assert not (tmp_path / "runs" / "mock_forward").exists()  # no collision with a forward-curriculum run
    ex = torch.load(run / "latest.pt", weights_only=False)["extra"]["curriculum"]
    assert ex["mode"] == "none" and ex["stage"] == 0
    # a forward-curriculum run can't be resumed from it by mistake
    with pytest.raises(ValueError):
        main(["--env", "mock", "--points", "mock", "--curriculum", "forward", "--run-dir", str(run), "--resume", "--steps", "10",
              "--no-transitions"])


def test_stall_is_off_by_default_so_only_the_step_cap_ends_an_idle_episode():
    from agent.train import _apply_overrides
    import argparse

    assert EnvConfig().stall_steps is None
    sec = Section(name="t", start_pos=(0.0, 0.0), goal=Goal(center=(20.0, 0.0)))
    cfg = EnvConfig(max_steps=30, start_jitter=0.0, hold_time_s=0.02)  # stall_steps left at its default
    env = GOIEnv(ScriptedBackend([(0.0, 0.0, 1)]), cfg, section=sec)
    env.reset()
    for k in range(100):
        _, _, term, trunc, info = env.step(0)
        if term or trunc:
            break
    assert k == 29 and trunc and not term and not info["stalled"]  # idle the whole time, ended only by the cap
    ns = dict(action_mode="offset", num_angles=None, resync=False, recenter_cursor="off", stall_steps=None,
              fall_penalty=None, death_penalty=None, no_death=False)
    assert _apply_overrides(EnvConfig(), argparse.Namespace(**ns)).stall_steps is None
    assert _apply_overrides(EnvConfig(), argparse.Namespace(**{**ns, "stall_steps": 200})).stall_steps == 200
    assert _apply_overrides(EnvConfig(), argparse.Namespace(**{**ns, "stall_steps": 0})).stall_steps is None


def test_one_line_per_episode_and_episode_limit(tmp_path, capsys):
    import csv
    from agent.train import main

    run = str(tmp_path / "run")
    args = ["--env", "mock", "--points", "mock", "--stage-size", "3", "--run-dir", run, "--no-transitions",
            "--print-every", "1000"]
    main(args + ["--episodes", "12"])  # a number of episodes instead of steps
    out = capsys.readouterr().out
    lines = [ln for ln in out.splitlines() if ln.startswith("ep ")]
    assert len(lines) == 12 and [int(ln.split("|")[0].split()[1]) for ln in lines] == list(range(12))
    rows = list(csv.DictReader(open(os.path.join(run, "episodes.csv"))))
    assert len(rows) == 12
    for ln, row in zip(lines, rows):
        want = "Success" if row["success"] == "1" else "Died" if row["died"] == "1" else "Step cap"
        assert f"| {want}" in ln
    assert "<== first" not in out  # no markers on the lines; the end-of-run summary has the first episodes
    summary1 = out[out.index("Run finished"):]
    for name in ("Success", "Died", "Step cap"):
        seen = [ln for ln in lines if f"| {name}" in ln]
        want = f"first at episode {int(seen[0].split('|')[0].split()[1])}" if seen else "not yet"
        assert want in [ln for ln in summary1.splitlines() if ln.strip().startswith(name + ":")][0]
    # resuming adds N more episodes and doesn't mark outcomes that already happened
    main(args + ["--episodes", "5", "--resume"])
    out2 = capsys.readouterr().out
    lines2 = [ln for ln in out2.splitlines() if ln.startswith("ep ")]
    assert len(lines2) == 5 and int(lines2[0].split("|")[0].split()[1]) == 12
    assert "<== first" not in out2
    assert "epsilon" in lines2[0] and "loss" in lines2[0] and "random actions" not in lines2[0] and "so far" not in lines2[0]  # no running totals on the lines
    # the totals are printed once, at the end of the run
    summary = out2[out2.index("Run finished"):]
    assert "Run finished: 5 episodes this run" in summary
    for name in ("Success", "Died", "Step cap"):
        assert f"  {name}: " in summary
    assert "first at episode" in summary or "not yet" in summary
    assert out.count("Run finished") == 1 and out2.count("Run finished") == 1
    assert len(list(csv.DictReader(open(os.path.join(run, "episodes.csv"))))) == 17


def test_default_run_is_200_episodes(tmp_path):
    ap_steps = []
    import agent.train as T

    orig = T.train
    T.train = lambda env, agent, args, extra, cur=None: ap_steps.append((args.steps, args.episodes))
    try:
        T.main(["--env", "mock", "--points", "mock", "--run-dir", str(tmp_path / "x"), "--no-transitions"])
        T.main(["--env", "mock", "--points", "mock", "--run-dir", str(tmp_path / "x"), "--no-transitions", "--episodes", "3"])
    finally:
        T.train = orig
    assert ap_steps == [(None, 200), (None, 3)]


def test_plot_learning_reads_partial_csv(tmp_path):
    from agent.plot_learning import main as plot_main, read_episodes, summarize

    csv_path = tmp_path / "episodes.csv"
    csv_path.write_text(
        "episode,env_steps,length,return,success,died,falls,stalled,best_progress,route_length,best_height,"
        "start_height,epsilon,mean_loss,wall_s,stage,n_stages,start_index,goal_index,from_frontier,stage_success_rate,advanced\n"
        "0,50,50,-3.0,0,1,0,0,1.5,20.4,1,1,0.99,,0.1,1,4,11,12,1,0.0,0\n"
        "1,120,70,-2.0,0,0,0,0,4.0,20.4,1,1,0.98,0.1,0.2,1,4,10,12,1,0.0,0\n"
        "2,150,30,12.0,1,0,0,0,20.4,20.4,1,1,0.98,0.1,0.3,1,4,10,12,1,0.33,1\n"
        "3,170,2")  # the last row is cut off mid-write
    rows = read_episodes(str(csv_path))
    assert len(rows) == 3  # the half-written row is ignored
    text = summarize(rows)
    assert "3 episodes" in text and "first success at episode 2" in text and "first died at episode 0" in text
    assert summarize([]) == "No finished episodes yet."
    pytest.importorskip("matplotlib")
    plot_main([str(tmp_path), "--window", "2"])
    assert (tmp_path / "learning_curves.png").stat().st_size > 1000
    assert (tmp_path / "loss_curve.png").stat().st_size > 1000
    assert not (tmp_path / "q_curve.png").exists()  # this older CSV has no Q-values  # episodes 1 and 2 have a loss, episode 0 doesn't
    # a single episode also works
    one = tmp_path / "one"
    one.mkdir()
    (one / "episodes.csv").write_text("episode,env_steps,length,return,success,died,stalled,best_progress\n0,10,10,1.0,0,0,0,2.0\n")
    plot_main([str(one)])
    assert (one / "learning_curves.png").exists() and not (one / "loss_curve.png").exists()  # no loss yet: no file


def test_fresh_start_archives_an_old_run_instead_of_mixing(tmp_path, capsys):
    import csv
    from agent.train import main

    run = tmp_path / "run"
    args = ["--env", "mock", "--points", "mock", "--run-dir", str(run), "--no-transitions", "--print-every", "1000"]
    main(args + ["--episodes", "4"])
    assert len(list(csv.DictReader(open(run / "episodes.csv")))) == 4
    capsys.readouterr()
    main(args + ["--episodes", "3"])  # no --resume: a fresh start
    out = capsys.readouterr().out
    old = [p for p in tmp_path.iterdir() if p.name.startswith("run_old_")]
    assert len(old) == 1 and "Starting fresh" in out and "run_old_" in out
    assert len(list(csv.DictReader(open(old[0] / "episodes.csv")))) == 4  # the old run is intact
    rows = list(csv.DictReader(open(run / "episodes.csv")))
    assert [int(r["episode"]) for r in rows] == [0, 1, 2]  # new run only, new network
    main(args + ["--episodes", "2", "--resume"])  # resume keeps the folder and adds to it
    assert len(list(csv.DictReader(open(run / "episodes.csv")))) == 5
    assert len([p for p in tmp_path.iterdir() if p.name.startswith("run_old_")]) == 1


def test_plot_learning_says_which_file_it_read(tmp_path, capsys):
    from agent.plot_learning import main as plot_main

    (tmp_path / "episodes.csv").write_text("episode,env_steps,length,return,success,died,stalled,best_progress\n0,10,10,1.0,0,0,0,2.0\n")
    pytest.importorskip("matplotlib")
    plot_main([str(tmp_path), "--out", str(tmp_path / "x.png")])
    assert f"episodes from {tmp_path / 'episodes.csv'}" in capsys.readouterr().out


def test_eval_loads_the_saved_model_and_writes_a_csv(tmp_path, capsys):
    import csv
    from agent.train import main

    run = str(tmp_path / "run")
    base = ["--env", "mock", "--points", "mock", "--run-dir", run, "--no-transitions", "--print-every", "1000"]
    with pytest.raises(SystemExit):  # nothing trained yet
        main(base + ["--eval", "2"])
    main(base + ["--episodes", "3"])
    capsys.readouterr()
    main(base + ["--eval", "4"])  # no --resume needed: it loads run/latest.pt
    out = capsys.readouterr().out
    assert out.count("eval ep") == 4 and "success_rate" in out
    rows = [r for r in csv.reader(open(os.path.join(run, "eval_dqn.csv"))) if r]
    assert rows[0][:3] == ["episode", "outcome", "steps"] and len(rows) == 4 + 1 + 1
    assert len(list(csv.DictReader(open(os.path.join(run, "episodes.csv"))))) == 3  # eval doesn't touch training logs
    main(base + ["--eval", "2", "--policy", "random"])
    assert os.path.exists(os.path.join(run, "eval_random.csv"))


def test_training_logs_q_values_and_plots_them(tmp_path):
    import csv
    from agent.plot_learning import main as plot_main
    from agent.train import main

    run = tmp_path / "run"
    main(["--env", "mock", "--points", "mock", "--run-dir", str(run), "--no-transitions", "--print-every", "1000",
          "--episodes", "5"])
    rows = list(csv.DictReader(open(run / "episodes.csv")))
    assert all(r["mean_max_q"] != "" and float(r["mean_max_q"]) >= float(r["mean_chosen_q"]) - 1e-6 for r in rows)
    pytest.importorskip("matplotlib")
    plot_main([str(run)])
    assert (run / "q_curve.png").stat().st_size > 1000
