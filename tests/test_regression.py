"""Golden regression tests: exact end-to-end eval metrics for every policy family.

Each test composes the same Hydra config as the CLI, runs a few episodes through
crowdnav.evaluate.evaluate(), and asserts the exact outcomes. Any diff means robot/
pedestrian/env/scenario behavior changed — that may be intended, but it must be noticed.

Updating goldens: only together with an equal-condition before/after comparison that
justifies the new behavior (see CLAUDE.md "Fair comparison" and the regression-check
skill). Never update numbers just to make the suite pass. Current values reproduce
deterministically (verified over repeated runs, CPU).

The golden values are platform-specific: identical seeds give identical RNG streams
everywhere, but libm/SIMD/compiler differences shift floats at the 1e-3 level, which
MPPI's long rollouts amplify into flipped episode outcomes. Exact comparison therefore
runs only on the platform the goldens were generated on (macOS arm64); elsewhere (CI,
ubuntu x86_64) assert_golden falls back to structural checks — every episode completes
and is accounted for, metric list lengths are consistent, and all values are finite.
"""

import math
import platform
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir

from crowdnav.evaluate import _make_test_env, evaluate
from crowdnav.factory import make_robot_policy

REPO = Path(__file__).resolve().parents[1]
ATTN_CKPT = REPO / "models/attn_gst_rl/GST_predictor_rand/checkpoints/41665.pt"

# where the golden values were generated; exact float comparison is only valid here
GOLDEN_PLATFORM = ("Darwin", "arm64")
ON_GOLDEN_PLATFORM = (platform.system(), platform.machine()) == GOLDEN_PLATFORM


def run_eval(overrides, episodes):
    with initialize_config_dir(config_dir=str(REPO / "configs"), version_base=None):
        cfg = compose(config_name="config", overrides=overrides)
    env = _make_test_env(cfg)
    policy = make_robot_policy(cfg, env)
    return evaluate(env, policy, episodes)


def assert_golden(metrics, golden):
    if not ON_GOLDEN_PLATFORM:
        assert_structure(metrics, episodes=len(golden["rewards"]))
        return
    outcomes = {k: metrics[k] for k in ("success", "collision", "timeout")}
    assert outcomes == {k: golden[k] for k in ("success", "collision", "timeout")}
    assert metrics["collision_cases"] == golden["collision_cases"]
    assert metrics["timeout_cases"] == golden["timeout_cases"]
    for key in ("nav_times", "rewards", "path_lens"):
        assert metrics[key] == pytest.approx(golden[key], abs=1e-3), key


def assert_structure(metrics, episodes):
    """Cross-platform sanity check: every episode ran and is accounted for."""
    assert metrics["success"] + metrics["collision"] + metrics["timeout"] == episodes
    assert len(metrics["collision_cases"]) == metrics["collision"]
    assert len(metrics["timeout_cases"]) == metrics["timeout"]
    assert len(metrics["nav_times"]) == metrics["success"]
    assert len(metrics["rewards"]) == episodes
    assert len(metrics["path_lens"]) == episodes
    for key in ("nav_times", "rewards", "path_lens"):
        assert all(math.isfinite(v) for v in metrics[key]), key


def test_orca():
    metrics = run_eval(["robot=orca"], episodes=5)
    assert_golden(
        metrics,
        {
            "success": 4, "collision": 1, "timeout": 0,
            "collision_cases": [3], "timeout_cases": [],
            "nav_times": [12.0, 17.0, 9.25, 11.25],
            "rewards": [37.5809, 25.5990, 27.7582, -6.7354, 29.4183],
            "path_lens": [11.2650, 15.0849, 8.5688, 8.0, 9.9192],
        },
    )


def test_social_force():
    metrics = run_eval(["robot=social_force"], episodes=5)
    assert_golden(
        metrics,
        {
            "success": 2, "collision": 3, "timeout": 0,
            "collision_cases": [0, 1, 2], "timeout_cases": [],
            "nav_times": [27.25, 37.5],
            "rewards": [-8.2784, -6.9451, -9.8347, 34.1270, 35.1174],
            "path_lens": [7.8461, 7.2093, 5.7722, 22.6167, 22.2596],
        },
    )


def test_mppi():
    # seeded sampling (robot.params.seed=42); cpu pinned — GPU kernels are not bit-stable
    metrics = run_eval(["robot=mppi", "robot.params.device=cpu"], episodes=3)
    assert_golden(
        metrics,
        {
            "success": 1, "collision": 2, "timeout": 0,
            "collision_cases": [0, 1], "timeout_cases": [],
            "nav_times": [15.5],
            "rewards": [-9.9534, -9.5381, 29.7247],
            "path_lens": [8.4765, 8.2689, 11.5368],
        },
    )


@pytest.mark.skipif(
    not (REPO / "data/datasets").exists(),
    reason="ETH/UCY data missing — run ./scripts/download_eth_ucy.sh",
)
def test_dataset_playback():
    metrics = run_eval(
        ["sim=dataset_playback", "pedestrian=playback", "robot=orca"], episodes=3
    )
    assert_golden(
        metrics,
        {
            "success": 1, "collision": 2, "timeout": 0,
            "collision_cases": [1, 2], "timeout_cases": [],
            "nav_times": [14.25],
            "rewards": [36.2977, -12.5, -5.6228],
            "path_lens": [12.4328, 4.25, 9.5335],
        },
    )


@pytest.mark.skipif(
    not ATTN_CKPT.exists(),
    reason="attn_gst_rl checkpoint not present (models/<method>/ is git-ignored)",
)
def test_attn_gst_rl():
    metrics = run_eval(
        ["robot=attn_gst_rl", f"robot.checkpoint={ATTN_CKPT.relative_to(REPO)}"],
        episodes=3,
    )
    assert_golden(
        metrics,
        {
            "success": 2, "collision": 1, "timeout": 0,
            "collision_cases": [0], "timeout_cases": [],
            "nav_times": [15.0, 17.0],
            "rewards": [-5.9425, 26.2181, 26.7648],
            "path_lens": [10.1294, 14.8802, 16.6970],
        },
    )
