"""Passing / crossing corridor-flow scenarios."""

import numpy as np
import pytest
from omegaconf import OmegaConf

from crowdnav.envs import CrowdEnv
from crowdnav.envs.core.actions import ActionXY
from crowdnav.envs.core.info import WallCollision
from crowdnav.envs.core.states import JointState
from crowdnav.envs.core.walls import as_wall_array, distance_to_walls, resolve_wall_contact
from crowdnav.envs.scenarios.passing import GOAL_OVERSHOOT
from crowdnav.pedestrian import PEDESTRIAN_POLICIES
from crowdnav.robot import ROBOT_POLICIES

FLOW_PARAMS = {
    "human_num": 12, "corridor_length": 20, "corridor_width": 4, "robot_travel": 12,
    "entrance_depth": 2, "robot_spawn_clearance": 2.0,
}


@pytest.fixture(params=["passing", "crossing"])
def flow_config(env_config, request):
    env_config.sim.scenario = request.param
    env_config.sim.update(FLOW_PARAMS)
    return env_config


def _make_env(config, case=0):
    env = CrowdEnv(config)
    env.phase = "test"
    env.test_case = case
    return env


def _in_corridor(axis, x, y, half_len, half_width):
    s, t = (x, y) if axis == 0 else (y, x)
    return abs(s) <= half_len + 1e-9 and abs(t) <= half_width + 1e-9


def test_initial_layout(flow_config):
    sim = flow_config.sim
    expected_axes = {0} if sim.scenario == "passing" else {0, 1}
    flows = set()
    for case in range(20):
        env = _make_env(flow_config, case)
        ob, _ = env.reset()
        assert env.observation_space.contains(ob)
        assert len(env.humans) == env.human_num == sim.human_num
        assert sorted(h.id for h in env.humans) == list(range(sim.human_num))

        robot = env.robot
        start, goal = np.array([robot.px, robot.py]), np.array([robot.gx, robot.gy])
        assert np.linalg.norm(goal - start) == pytest.approx(sim.robot_travel)

        for k, human in enumerate(env.humans):
            axis, direction = human.flow
            flows.add(human.flow)
            assert _in_corridor(axis, human.px, human.py,
                                sim.corridor_length / 2, sim.corridor_width / 2)
            # the goal lies just beyond the exit line of the human's own flow
            goal_s = human.gx if axis == 0 else human.gy
            assert goal_s == pytest.approx(
                direction * (sim.corridor_length / 2 + GOAL_OVERSHOOT)
            )
            assert np.linalg.norm(start - human.position) >= sim.robot_spawn_clearance
            for other in env.humans[k + 1:]:
                gap = np.linalg.norm(np.array(human.position) - np.array(other.position))
                assert gap >= human.radius + other.radius + flow_config.reward.discomfort_dist

    # both directions on every corridor axis show up
    assert flows == {(axis, d) for axis in expected_axes for d in (-1, 1)}


def test_arrived_humans_reenter_at_entrance(flow_config):
    sim = flow_config.sim
    env = CrowdEnv(flow_config)
    env.phase = "test"
    env.reset()
    half = sim.corridor_length / 2
    respawns = 0
    for _ in range(150):
        before = list(env.humans)
        for human in before:  # nobody lingers beyond its exit line
            axis, direction = human.flow
            assert direction * (human.px if axis == 0 else human.py) < half
        _, _, term, trunc, _ = env.step(np.zeros(2))
        assert len(env.humans) == env.human_num == sim.human_num
        for old, new in zip(before, env.humans, strict=True):
            if new is old:
                continue
            respawns += 1
            assert new.id == old.id and new.flow == old.flow
            axis, direction = new.flow
            s = new.px if axis == 0 else new.py
            # in the entrance buffer just outside its flow's start end (or queued
            # further out), within the corridor width
            assert direction * s + half <= 1e-9
            assert abs(new.py if axis == 0 else new.px) <= sim.corridor_width / 2
        if term or trunc:  # the idle robot got hit: carry on with the next case
            env.reset()
    assert respawns > 0


def test_deterministic_per_case(flow_config):
    def rollout():
        env = _make_env(flow_config, case=3)
        env.reset()
        for _ in range(60):
            _, _, term, trunc, _ = env.step(np.array([0.5, 0.0]))
            if term or trunc:
                break
        return np.array([[h.px, h.py, h.gx, h.gy] for h in env.humans])

    np.testing.assert_array_equal(rollout(), rollout())


def test_rejects_variable_population_and_playback(flow_config):
    flow_config.sim.human_num_range = 2
    with pytest.raises(ValueError, match="human_num_range"):
        CrowdEnv(flow_config)
    flow_config.sim.human_num_range = 0
    flow_config.pedestrian.name = "playback"
    with pytest.raises(ValueError, match="playback"):
        CrowdEnv(flow_config)


def test_walls_outline_the_corridors(flow_config):
    sim = flow_config.sim
    walls = CrowdEnv(flow_config).walls
    half_w = sim.corridor_width / 2
    if sim.scenario == "passing":
        # two full-length walls at y = +-width/2
        assert len(walls) == 2
        assert sorted(walls[:, 1]) == [-half_w, half_w]
    else:
        # four walls per corridor, opening up at the junction
        assert len(walls) == 8
        assert np.all(np.max(np.abs(walls[:, :2]), axis=1) >= half_w)
        assert np.all(np.max(np.abs(walls[:, 2:]), axis=1) >= half_w)
    # axis-aligned
    assert np.all((walls[:, 0] == walls[:, 2]) | (walls[:, 1] == walls[:, 3]))


@pytest.mark.parametrize("pedestrian", ["orca", "social_force"])
def test_pedestrians_never_overlap_walls(flow_config, pedestrian):
    flow_config.pedestrian.name = pedestrian
    if pedestrian == "social_force":
        flow_config.pedestrian.params = {"A": 2.0, "B": 1.0, "KI": 1.0}
    env = CrowdEnv(flow_config)
    env.phase = "test"
    env.reset()
    for _ in range(120):
        _, _, term, trunc, _ = env.step(np.zeros(2))
        for human in env.humans:
            gap = distance_to_walls(env.walls, human.px, human.py)
            assert gap >= human.radius - 1e-9
        if term or trunc:
            env.reset()


def test_robot_hitting_a_wall_is_a_collision(flow_config):
    flow_config.sim.human_num = 1
    env = _make_env(flow_config)
    env.reset()
    # drive straight at the nearest wall, perpendicular to the robot's corridor
    along_x = abs(env.robot.gx - env.robot.px) > abs(env.robot.gy - env.robot.py)
    action = np.array([0.0, 1.0]) if along_x else np.array([1.0, 0.0])
    for _ in range(40):
        _, reward, term, trunc, info = env.step(action)
        if term or trunc:
            break
    assert term and isinstance(info["info"], WallCollision)
    assert reward == flow_config.reward.collision_penalty


def test_state_obs_reports_walls_only_when_present(flow_config, env_config):
    flow_config.obs.type = "state"
    env = _make_env(flow_config)
    ob, _ = env.reset()
    assert env.observation_space.contains(ob)
    np.testing.assert_allclose(ob["walls"], env.walls)

    # a scenario without walls keeps the original observation
    plain = OmegaConf.create(OmegaConf.to_container(env_config))
    plain.sim.scenario = "circle_crossing"
    plain.obs.type = "state"
    plain_env = CrowdEnv(plain)
    plain_ob, _ = plain_env.reset()
    assert len(plain_env.walls) == 0 and "walls" not in plain_ob


def test_resolve_wall_contact():
    walls = as_wall_array([((-5, 1), (5, 1))])
    # free motion is untouched
    assert resolve_wall_contact(walls, (0, 0), (0.2, 0.1), 0.3) == (0.2, 0.1)
    # moving into the wall: stopped touching it, sliding along it
    x, y = resolve_wall_contact(walls, (0, 0.6), (0.2, 0.9), 0.3)
    assert (x, y) == pytest.approx((0.2, 0.7))
    # a step long enough to jump the wall stays on the starting side
    x, y = resolve_wall_contact(walls, (0, 0.65), (0, 1.35), 0.3)
    assert (x, y) == pytest.approx((0, 0.7))


def test_orca_does_not_cross_a_wall():
    # the goal lies straight behind a wall: ORCA must stop short of it
    policy = PEDESTRIAN_POLICIES["orca"](time_step=0.25)
    policy.set_walls(as_wall_array([((-5, 1), (5, 1))]))
    px, py, vx, vy = 0.0, 0.0, 0.0, 0.0
    for _ in range(40):
        action = policy.predict(JointState([px, py, vx, vy, 0.3, 0, 5, 1, 0], []))
        px, py, vx, vy = px + action.vx * 0.25, py + action.vy * 0.25, action.vx, action.vy
        assert py <= 1 - 0.3 + 1e-6


def test_social_force_is_pushed_off_a_wall():
    state = JointState([0, 0.5, 0, 0, 0.3, 5, 0.5, 1, 0], [])
    free = PEDESTRIAN_POLICIES["social_force"](time_step=0.25)
    walled = PEDESTRIAN_POLICIES["social_force"](time_step=0.25)
    walled.set_walls(as_wall_array([((-5, 1), (5, 1))]))
    assert free.predict(state).vy == pytest.approx(0)
    assert walled.predict(state).vy < 0  # away from the wall at y = 1


def test_mppi_wall_distance_matches_the_simulator():
    import torch

    from crowdnav.robot.gst_mppi.policy import _wall_distance as gst_wall_distance
    from crowdnav.robot.mppi.policy import _wall_distance

    walls = as_wall_array([((-5, 1), (5, 1)), ((2, -4), (2, -1)), ((-3, -3), (0, -1))])
    points = np.random.default_rng(0).uniform(-6, 6, size=(50, 2))
    expected = [distance_to_walls(walls, x, y) for x, y in points]
    for fn in (_wall_distance, gst_wall_distance):
        got = fn(torch.tensor(points), torch.tensor(walls)).numpy()
        np.testing.assert_allclose(got, expected, atol=1e-9)


@pytest.mark.parametrize("robot", ["orca", "social_force", "mppi"])
def test_wall_aware_robots_run_with_the_wall_observation(flow_config, robot):
    flow_config.obs.type = "state"
    env = _make_env(flow_config)
    params = {"horizon": 12, "num_samples": 256} if robot == "mppi" else {}
    policy = ROBOT_POLICIES[robot](time_step=0.25, **params)
    ob, _ = env.reset()
    policy.reset()
    assert "walls" in ob
    for _ in range(30):
        action = policy.act(ob)
        assert isinstance(action, ActionXY)
        ob, _, term, trunc, info = env.step(action)
        if term or trunc:
            assert not isinstance(info["info"], WallCollision)
            break
