import numpy as np

from crowdnav.envs import CrowdEnv
from crowdnav.envs.core.actions import ActionXY
from crowdnav.envs.core.states import JointState
from crowdnav.pedestrian import PEDESTRIAN_POLICIES
from crowdnav.robot import ROBOT_POLICIES


def test_registries():
    assert {"orca", "social_force"} <= set(PEDESTRIAN_POLICIES)
    assert {"orca", "social_force", "mppi", "attn_gst_rl", "sarl"} <= set(ROBOT_POLICIES)


def test_pedestrian_policies_produce_actions():
    state = JointState(
        [0, 0, 0, 0, 0.3, 5, 5, 1, 0],
        [[2, 2, 0, 0, 0.3], [-2, 1, 0.5, 0, 0.3]],
    )
    for name in ["orca", "social_force"]:
        action = PEDESTRIAN_POLICIES[name](time_step=0.25).predict(state)
        assert isinstance(action, ActionXY)
        assert np.linalg.norm(action) <= 1.0 + 1e-6


def test_sarl_policy_produces_valid_actions(env_config):
    from omegaconf import OmegaConf

    env_config.obs.type = "state"
    env = CrowdEnv(env_config)
    env.phase = "test"
    policy = ROBOT_POLICIES["sarl"](
        time_step=0.25,
        network={
            "mlp1_dims": [150, 100], "mlp2_dims": [100, 50],
            "attention_dims": [100, 100, 1], "mlp3_dims": [150, 100, 100, 1],
            "with_global_state": True, "with_om": False,
            "cell_num": 4, "cell_size": 1.0, "om_channel_size": 3,
        },
        reward=OmegaConf.to_container(env_config.reward),
    )
    ob, _ = env.reset()
    for _ in range(3):
        action = policy.act(ob)  # untrained network still yields a valid greedy action
        assert isinstance(action, ActionXY)
        assert np.linalg.norm(action) <= 1.0 + 1e-6
        ob, _, term, trunc, _ = env.step(action)
        assert not (term or trunc)


def test_mppi_robot_reaches_goal_sometimes(env_config):
    env_config.obs.type = "state"
    env = CrowdEnv(env_config)
    env.phase = "test"
    policy = ROBOT_POLICIES["mppi"](time_step=0.25, horizon=12, num_samples=256)
    successes = 0
    for _ in range(3):
        ob, _ = env.reset()
        policy.reset()
        while True:
            action = policy.act(ob)
            assert isinstance(action, ActionXY)
            assert np.linalg.norm(action) <= 1.0 + 1e-6
            ob, _, term, trunc, info = env.step(action)
            if term or trunc:
                successes += type(info["info"]).__name__ == "ReachGoal"
                break
    assert successes >= 2  # MPPI with only 5 humans should mostly succeed


def test_orca_robot_reaches_goal_sometimes(env_config):
    env_config.obs.type = "state"
    env = CrowdEnv(env_config)
    env.phase = "test"
    policy = ROBOT_POLICIES["orca"](time_step=0.25)
    successes = 0
    for _ in range(5):
        ob, _ = env.reset()
        policy.reset()
        while True:
            ob, _, term, trunc, info = env.step(policy.act(ob))
            if term or trunc:
                successes += type(info["info"]).__name__ == "ReachGoal"
                break
    assert successes >= 3  # ORCA with only 5 humans should mostly succeed
