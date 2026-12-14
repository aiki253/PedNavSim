"""Evaluate any robot policy (RL / reactive / MPC) with one unified loop.

Episodes map to deterministic test cases (case k uses seed offset + k), so
eval.num_workers > 1 splits the episode range across processes and covers the
exact same case set as a sequential run.

Examples:
  uv run python -m crowdnav.evaluate robot=orca eval.episodes=100
  uv run python -m crowdnav.evaluate robot=mppi eval.episodes=500 eval.num_workers=8
  uv run python -m crowdnav.evaluate robot=attn_gst_rl robot.checkpoint=models/attn_gst_rl/GST_predictor_rand/checkpoints/41665.pt
  uv run python -m crowdnav.evaluate robot=attn_gst_rl eval.visualize=true eval.episodes=5
"""

import json
import logging
import multiprocessing as mp
from pathlib import Path

import hydra
import numpy as np
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf

from crowdnav.envs.core.info import Collision, Danger, ReachGoal, Timeout
from crowdnav.factory import make_env, make_robot_policy

log = logging.getLogger(__name__)


def evaluate(env, policy, episodes, visualize=False, episode_offset=0, frames=None):
    """Run `episodes` episodes and return raw metrics (aggregatable across workers).

    `episode_offset` only shifts the episode numbers used in logs and in the
    collision/timeout case lists, so parallel chunks report global case indices.
    `frames` (a list) enables headless rendering: every rendered frame is
    appended to it as an RGBA array (the env must use render_mode="rgb_array").
    """
    render = visualize or frames is not None
    results = {"success": 0, "collision": 0, "timeout": 0}
    rewards_all, nav_times, path_lens = [], [], []
    intrusion_ratios, min_dists = [], []
    collision_cases, timeout_cases = [], []

    for episode in range(episodes):
        ob, _ = env.reset()
        policy.reset()
        episode_reward = 0.0
        steps, too_close = 0, 0
        path_len = 0.0
        last_pos = np.array(env.robot.position)

        while True:
            action = policy.act(ob)
            if render:
                if getattr(policy, "last_pred_rel", None) is not None:
                    env.set_gst_predictions(policy.last_pred_rel)
                if getattr(policy, "render_data", None) is not None:
                    env.set_render_data(policy.render_data)
                frame = env.render()
                if frames is not None:
                    frames.append(frame)
            ob, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            steps += 1
            path_len += np.linalg.norm(np.array(env.robot.position) - last_pos)
            last_pos = np.array(env.robot.position)

            episode_info = info["info"]
            if isinstance(episode_info, Danger):
                too_close += 1
                min_dists.append(episode_info.min_dist)

            if terminated or truncated:
                break

        global_episode = episode_offset + episode
        rewards_all.append(episode_reward)
        path_lens.append(path_len)
        intrusion_ratios.append(too_close / steps * 100)
        if isinstance(episode_info, ReachGoal):
            results["success"] += 1
            nav_times.append(env.global_time)
        elif isinstance(episode_info, Collision):
            results["collision"] += 1
            collision_cases.append(global_episode)
        elif isinstance(episode_info, Timeout):
            results["timeout"] += 1
            timeout_cases.append(global_episode)
        log.info(
            f"episode {global_episode}: {episode_info} in {steps} steps, reward {episode_reward:.2f}"
        )

    return {
        **results,
        "rewards": rewards_all,
        "nav_times": nav_times,
        "path_lens": path_lens,
        "intrusion_ratios": intrusion_ratios,
        "min_dists": min_dists,
        "collision_cases": collision_cases,
        "timeout_cases": timeout_cases,
        "time_limit": env.time_limit,
    }


def _log_summary(m, episodes):
    n = episodes
    log.info(
        f"success rate: {m['success']/n:.2f}, collision rate: {m['collision']/n:.2f}, "
        f"timeout rate: {m['timeout']/n:.2f}, "
        f"nav time: {np.mean(m['nav_times']) if m['nav_times'] else m['time_limit']:.2f}s, "
        f"path length: {np.mean(m['path_lens']):.2f}, "
        f"intrusion ratio: {np.mean(m['intrusion_ratios']):.2f}%, "
        f"min intrusion dist: {np.mean(m['min_dists']) if m['min_dists'] else 0:.2f}, "
        f"avg reward: {np.mean(m['rewards']):.2f}"
    )
    log.info("collision cases: " + " ".join(map(str, sorted(m["collision_cases"]))))
    log.info("timeout cases: " + " ".join(map(str, sorted(m["timeout_cases"]))))


def _write_metrics(m, episodes, out_dir):
    """Dump summary + per-episode metrics as JSON so runs can be compared exactly
    (scripts/compare_evals.py) instead of parsing the human-readable log."""
    n = episodes
    payload = {
        "episodes": n,
        "success_rate": m["success"] / n,
        "collision_rate": m["collision"] / n,
        "timeout_rate": m["timeout"] / n,
        "nav_time_mean": float(np.mean(m["nav_times"])) if m["nav_times"] else m["time_limit"],
        "path_len_mean": float(np.mean(m["path_lens"])),
        "intrusion_ratio_mean": float(np.mean(m["intrusion_ratios"])),
        "min_dist_mean": float(np.mean(m["min_dists"])) if m["min_dists"] else 0.0,
        "reward_mean": float(np.mean(m["rewards"])),
        **{
            k: m[k]
            for k in (
                "success", "collision", "timeout",
                "collision_cases", "timeout_cases",
                "nav_times", "rewards", "path_lens", "intrusion_ratios", "min_dists",
            )
        },
    }
    path = Path(out_dir) / "metrics.json"
    path.write_text(json.dumps(payload, indent=2, default=float) + "\n")
    log.info(f"metrics written to {path}")


def _write_video(frames, path, time_step):
    """Write captured RGBA frames as an animated GIF (played at 2x real time)."""
    path = Path(path)
    if path.suffix != ".gif":
        raise ValueError(f"eval.video must be a .gif path, got: {path}")
    if not frames:
        raise RuntimeError("no frames were captured; cannot write video")
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    images = [Image.fromarray(np.asarray(f)).convert("RGB") for f in frames]
    images[0].save(
        path,
        save_all=True,
        append_images=images[1:],
        duration=int(time_step * 1000 / 2),
        loop=0,
        optimize=True,
    )
    log.info(f"video written to {path} ({len(images)} frames)")


def _merge_metrics(chunks):
    merged = {k: 0 for k in ("success", "collision", "timeout")}
    for key in (
        "rewards",
        "nav_times",
        "path_lens",
        "intrusion_ratios",
        "min_dists",
        "collision_cases",
        "timeout_cases",
    ):
        merged[key] = [x for c in chunks for x in c[key]]
    for key in ("success", "collision", "timeout"):
        merged[key] = sum(c[key] for c in chunks)
    merged["time_limit"] = chunks[0]["time_limit"]
    return merged


def _make_test_env(cfg, seed_offset=0, render_mode=None, render_axis=None):
    env = make_env(cfg, render_mode=render_mode, render_axis=render_axis)
    env.phase = "test"
    # test case k in this env replays global case seed_offset + k
    env.this_seed = cfg.seed + seed_offset
    if cfg.eval.test_case >= 0:
        env.test_case = cfg.eval.test_case
    return env


def _worker(cfg_yaml, start, count):
    """Evaluate episodes [start, start + count) in a spawned process."""
    logging.basicConfig(level=logging.INFO, format="[worker] %(message)s")
    cfg = OmegaConf.create(cfg_yaml)
    env = _make_test_env(cfg, seed_offset=start)
    policy = make_robot_policy(cfg, env)
    return evaluate(env, policy, count, episode_offset=start)


@hydra.main(config_path="../configs", config_name="config", version_base=None)
def main(cfg):
    log.info("config:\n" + OmegaConf.to_yaml(cfg, resolve=True))

    episodes = cfg.eval.episodes
    video_path = cfg.eval.get("video", None)
    if video_path and cfg.eval.visualize:
        raise ValueError(
            "eval.video records headlessly and cannot be combined with "
            "eval.visualize=true; set one of the two"
        )
    num_workers = cfg.eval.get("num_workers", 1)
    if (cfg.eval.visualize or video_path) and num_workers > 1:
        log.warning("rendering is sequential; forcing eval.num_workers=1")
        num_workers = 1
    num_workers = max(1, min(num_workers, episodes))

    if num_workers > 1:
        # split the episode range into contiguous chunks; each worker rebuilds
        # env + policy and replays its slice of the deterministic case sequence
        cfg_yaml = OmegaConf.to_yaml(cfg, resolve=True)
        counts = [episodes // num_workers] * num_workers
        for i in range(episodes % num_workers):
            counts[i] += 1
        starts = np.cumsum([0] + counts[:-1]).tolist()
        log.info(f"evaluating {episodes} episodes across {num_workers} workers")

        ctx = mp.get_context("spawn")
        with ctx.Pool(num_workers) as pool:
            chunks = pool.starmap(
                _worker, [(cfg_yaml, s, c) for s, c in zip(starts, counts, strict=True)]
            )
        merged = _merge_metrics(chunks)
        _log_summary(merged, episodes)
        _write_metrics(merged, episodes, HydraConfig.get().runtime.output_dir)
        return

    render_axis = None
    if video_path:
        import matplotlib

        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt

        _, render_axis = plt.subplots(figsize=(6, 6), dpi=80)
    elif cfg.eval.visualize:
        import matplotlib.pyplot as plt

        _, render_axis = plt.subplots(figsize=(7, 7))
        plt.ion()
        plt.show()

    env = _make_test_env(
        cfg,
        render_mode="rgb_array" if video_path else "human" if cfg.eval.visualize else None,
        render_axis=render_axis,
    )
    if render_axis is not None:
        # dataset scenarios span their own world extent; the circle arena uses +-6.5
        bounds = getattr(env.scenario, "render_bounds", None)
        if bounds is not None:
            xmin, xmax, ymin, ymax = bounds
            render_axis.set_xlim(xmin, xmax)
            render_axis.set_ylim(ymin, ymax)
            render_axis.set_aspect("equal")
        else:
            render_axis.set_xlim(-6.5, 6.5)
            render_axis.set_ylim(-6.5, 6.5)
    policy = make_robot_policy(cfg, env)
    if (cfg.eval.visualize or video_path) and hasattr(policy, "viz_enabled"):
        policy.viz_enabled = True
        render_cfg = cfg.get("render")
        if render_cfg is not None:
            policy.viz_num_samples = int(render_cfg.mppi.num_sampled_trajs)
    frames = [] if video_path else None
    metrics = evaluate(env, policy, episodes, visualize=cfg.eval.visualize, frames=frames)
    if video_path:
        _write_video(frames, video_path, cfg.sim.time_step)
    _log_summary(metrics, episodes)
    _write_metrics(metrics, episodes, HydraConfig.get().runtime.output_dir)


if __name__ == "__main__":
    main()
