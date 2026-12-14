"""Dataset-playback scenario: pedestrians must replay the ETH/UCY recordings exactly."""

from pathlib import Path

import numpy as np
import pytest
from omegaconf import OmegaConf

from crowdnav.envs import CrowdEnv
from crowdnav.envs.scenarios.dataset_playback import load_scene

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "datasets"

pytestmark = pytest.mark.skipif(
    not DATA_PATH.exists(),
    reason="ETH/UCY data not downloaded (run scripts/download_eth_ucy.sh)",
)


@pytest.fixture
def playback_config(env_config):
    env_config.sim.scenario = "dataset_playback"
    env_config.sim.human_num = 26  # >= peak concurrency of the eth scene at 4 fps
    env_config.sim.randomize_attributes = False
    env_config.sim.dataset = OmegaConf.create(
        {"path": str(DATA_PATH), "scenes": ["eth"], "min_people": 5, "interval_factor": 3}
    )
    env_config.pedestrian = OmegaConf.create({"name": "playback", "params": {}})
    env_config.humans.random_goal_changing = False
    env_config.humans.end_goal_changing = False
    return env_config


def test_playback_matches_recording(playback_config):
    env = CrowdEnv(playback_config)
    env.phase = "test"
    data = load_scene("eth", 1.0 / playback_config.sim.time_step, str(DATA_PATH))

    checks = 0
    for _ in range(3):
        env.reset()
        for _ in range(60):
            _, _, term, trunc, _ = env.step(np.array([0.5, 0.0]))
            frame = env.scenario.frame
            # every human sits exactly on its recorded position for the current frame
            for human in env.humans:
                start, positions, _ = data.track(human.ped_idx)
                np.testing.assert_allclose(
                    (human.px, human.py), positions[frame - start], atol=1e-9
                )
                checks += 1
            # the population equals the recording's (no slots ran out for eth)
            assert len(env.humans) == len(data.peds_present(frame))
            if term or trunc:
                break
    assert checks > 100


def test_playback_obs_and_determinism(playback_config):
    for obs_type in ["graph", "graph_pred", "state"]:
        playback_config.obs.type = obs_type

        def rollout():
            env = CrowdEnv(playback_config)
            env.phase = "test"
            env.this_seed = 7
            ob, _ = env.reset()
            total = 0.0
            for _ in range(30):
                assert env.observation_space.contains(ob)
                ob, r, term, trunc, _ = env.step(np.array([0.5, 0.0]))
                total += r
                if term or trunc:
                    break
            return total, np.array(env.robot.position)

        total1, pos1 = rollout()
        total2, pos2 = rollout()
        assert total1 == total2
        np.testing.assert_allclose(pos1, pos2)
