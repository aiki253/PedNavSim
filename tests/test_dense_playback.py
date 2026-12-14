"""Dense-playback scenario: pedestrians must replay the MADRAS recordings exactly."""

from pathlib import Path

import numpy as np
import pytest
from omegaconf import OmegaConf

from crowdnav.envs import CrowdEnv
from crowdnav.envs.scenarios.dense_playback import load_scene

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "datasets"

pytestmark = pytest.mark.skipif(
    not (DATA_PATH / "madras_dataset").exists(),
    reason="MADRAS data not downloaded (run scripts/download_madras.sh)",
)


@pytest.fixture
def dense_config(env_config):
    env_config.sim.scenario = "dense_playback"
    env_config.sim.human_num = 30  # >= peak concurrency of topview_2f at 4 fps
    env_config.sim.randomize_attributes = False
    env_config.sim.dataset = OmegaConf.create(
        {
            "path": str(DATA_PATH),
            "scenes": ["topview_2f"],  # smallest sequence, keeps the test fast
            "min_people": 10,
            "interval_factor": 3,
        }
    )
    env_config.pedestrian = OmegaConf.create({"name": "playback", "params": {}})
    env_config.humans.random_goal_changing = False
    env_config.humans.end_goal_changing = False
    return env_config


def test_dense_playback_matches_recording(dense_config):
    env = CrowdEnv(dense_config)
    env.phase = "test"
    data = load_scene("topview_2f", 1.0 / dense_config.sim.time_step, str(DATA_PATH))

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
            # the population equals the recording's (no slots ran out for topview_2f)
            assert len(env.humans) == len(data.peds_present(frame))
            if term or trunc:
                break
    assert checks > 100


def test_dense_playback_obs_and_determinism(dense_config):
    for obs_type in ["graph", "graph_pred", "state"]:
        dense_config.obs.type = obs_type

        def rollout():
            env = CrowdEnv(dense_config)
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


def test_dense_loader_track_continuity(dense_config):
    """Resampled tracks must be per-frame dense: every listed person has one position
    per frame between its start and end frame."""
    data = load_scene("topview_2f", 4.0, str(DATA_PATH))
    for i in range(len(data.people_coords)):
        n = data.people_end_frame[i] - data.people_start_frame[i] + 1
        if n > 0:
            assert len(data.people_coords[i]) == n
            assert len(data.people_vels[i]) == n
