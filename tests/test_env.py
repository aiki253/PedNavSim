import numpy as np
import pytest

from crowdnav.envs import CrowdEnv


@pytest.mark.parametrize("obs_type", ["graph", "graph_pred", "graph_gst", "state"])
def test_env_obs_builders(env_config, obs_type):
    env_config.obs.type = obs_type
    env = CrowdEnv(env_config)
    env.phase = "test"
    ob, _ = env.reset()
    assert env.observation_space.contains(ob)
    for _ in range(10):
        ob, reward, terminated, truncated, info = env.step(np.array([0.3, 0.1]))
        assert env.observation_space.contains(ob)
        assert "info" in info
        if terminated or truncated:
            break


def test_env_is_deterministic_per_case(env_config):
    def rollout():
        env = CrowdEnv(env_config)
        env.phase = "test"
        env.this_seed = 42
        ob, _ = env.reset()
        total = 0.0
        for _ in range(20):
            ob, r, term, trunc, _ = env.step(np.array([0.5, 0.0]))
            total += r
            if term or trunc:
                break
        return total, np.array(env.robot.position)

    total1, pos1 = rollout()
    total2, pos2 = rollout()
    assert total1 == total2
    np.testing.assert_allclose(pos1, pos2)


def test_variable_human_num(env_config):
    env_config.sim.human_num = 6
    env_config.sim.human_num_range = 2
    env = CrowdEnv(env_config)
    env.phase = "train"
    env.reset()
    for _ in range(100):
        _, _, term, trunc, _ = env.step(np.zeros(2))
        assert 4 <= env.human_num <= 8
        assert len(env.humans) == env.human_num
        if term or trunc:
            env.reset()


def test_unicycle_kinematics(env_config):
    env_config.robot.kinematics = "unicycle"
    env = CrowdEnv(env_config)
    env.phase = "train"
    env.reset()
    theta0 = env.robot.theta
    for _ in range(5):
        _, _, term, trunc, _ = env.step(np.array([0.05, 0.05]))
        if term or trunc:
            break
    assert env.robot.theta != theta0
