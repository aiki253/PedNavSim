"""PPO training for the attn_gst_rl method (invoked via crowdnav/train.py).

GstVecWrapper is the training-time counterpart of the prediction processing in
inference.py: it fills GST predictions into spatial_edges and adds the
prediction-based social penalty (port of the old VecPretextNormalize).
"""

import logging
import os
import time
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import wandb
from omegaconf import OmegaConf

from crowdnav.envs.vec_env import TorchVecEnv, make_vec_envs
from crowdnav.robot.attn_gst_rl import network_utils
from crowdnav.robot.attn_gst_rl.model import Policy
from crowdnav.robot.attn_gst_rl.ppo import PPO
from crowdnav.robot.attn_gst_rl.storage import RolloutStorage

log = logging.getLogger(__name__)


class GstVecWrapper:
    """Runs the GST predictor over past human positions, writes the predictions into
    spatial_edges (robot frame), sorts humans by distance, and adds the discounted
    penalty for intruding into predicted future positions."""

    def __init__(self, venv, predictor, cfg, device):
        self.venv = venv
        self.device = torch.device(device)
        self.predictor = predictor
        self.num_envs = venv.num_envs
        self.observation_space = venv.observation_space
        self.action_space = venv.action_space

        self.max_human_num = cfg.sim.human_num + cfg.sim.human_num_range
        self.predict_steps = cfg.sim.predict_steps
        self.pred_interval = int(cfg.sim.pred_timestep // cfg.sim.time_step)
        self.buffer_len = (predictor.obs_seq_len - 1) * self.pred_interval + 1
        self.collision_penalty = cfg.reward.collision_penalty
        self.penalty_radius = cfg.robot.body.radius + cfg.sim.humans.radius

    def reset(self):
        self.traj_buffer = deque(
            list(-torch.ones((self.buffer_len, self.num_envs, self.max_human_num, 2),
                             device=self.device) * 999),
            maxlen=self.buffer_len,
        )
        self.mask_buffer = deque(
            list(torch.zeros((self.buffer_len, self.num_envs, self.max_human_num, 1),
                             dtype=torch.bool, device=self.device)),
            maxlen=self.buffer_len,
        )
        obs = self.venv.reset()
        obs, _ = self._process(obs, rews=None)
        return obs

    def step(self, actions):
        obs, rews, done, infos = self.venv.step(actions)
        obs, rews = self._process(obs, rews)
        return obs, rews, done, infos

    def close(self):
        self.venv.close()

    def _process(self, O, rews):
        human_pos = O["robot_node"][:, :, :2] + O["spatial_edges"][:, :, :2]
        self.traj_buffer.append(human_pos)
        self.mask_buffer.append(O["visible_masks"].bool().unsqueeze(-1))
        in_traj = torch.stack(list(self.traj_buffer)).permute(1, 2, 0, 3)[:, :, :: self.pred_interval]
        in_mask = torch.stack(list(self.mask_buffer)).permute(1, 2, 0, 3).float()[:, :, :: self.pred_interval]

        out_traj, out_mask = self.predictor.forward(in_traj, in_mask)
        out_mask = out_mask.bool()

        # social penalty for intruding into predicted future positions
        if rews is not None:
            hr_dist_future = out_traj[:, :, :, :2] - O["robot_node"][:, :, :2].unsqueeze(1)
            collision_idx = torch.norm(hr_dist_future, dim=-1) < self.penalty_radius
            collision_idx = torch.logical_and(collision_idx, out_mask)
            coefficients = 2.0 ** torch.arange(
                2, self.predict_steps + 2, device=self.device
            ).reshape((1, 1, self.predict_steps))
            penalties = self.collision_penalty / coefficients
            reward_future = collision_idx.to(torch.float) * penalties
            reward_future, _ = torch.min(reward_future.reshape(self.num_envs, -1), dim=1)
            rews = rews + reward_future.reshape(self.num_envs, 1).cpu()

        # world frame -> robot frame; fill predictions where valid
        robot_pos = O["robot_node"][:, :, :2].unsqueeze(1)
        out_traj[:, :, :, :2] = out_traj[:, :, :, :2] - robot_pos
        out_mask_rep = out_mask.repeat(1, 1, self.predict_steps * 2)
        new_spatial_edges = out_traj[:, :, :, :2].reshape(self.num_envs, self.max_human_num, -1)
        O["spatial_edges"][:, :, 2:][out_mask_rep] = new_spatial_edges[out_mask_rep]

        # sort humans by current distance to the robot
        hr_dist_cur = torch.linalg.norm(O["spatial_edges"][:, :, :2], dim=-1)
        sorted_idx = torch.argsort(hr_dist_cur, dim=1)
        for i in range(self.num_envs):
            O["spatial_edges"][i] = O["spatial_edges"][i][sorted_idx[i]]

        return O, rews


def train(cfg, out_dir):
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)
    device = torch.device(cfg.device)
    tcfg = cfg.train

    envs = TorchVecEnv(make_vec_envs(cfg, tcfg.num_processes, cfg.seed), device)
    if cfg.robot.obs.type == "graph_gst":
        from crowdnav.predictors.gst import GstPredictor

        predictor = GstPredictor(cfg.robot.gst_model_dir, device=device)
        envs = GstVecWrapper(envs, predictor, cfg, device)

    actor_critic = Policy(
        envs.observation_space.spaces,
        envs.action_space,
        base=cfg.robot.base,
        base_kwargs=cfg.robot.network,
    )
    if tcfg.resume:
        actor_critic.load_state_dict(torch.load(tcfg.resume, map_location=device, weights_only=True))
        log.info(f"resumed from {tcfg.resume}")
    nn.DataParallel(actor_critic).to(device)

    agent = PPO(
        actor_critic, tcfg.clip_param, tcfg.ppo_epoch, tcfg.num_mini_batch,
        tcfg.value_loss_coef, tcfg.entropy_coef,
        lr=tcfg.lr, eps=tcfg.eps, max_grad_norm=tcfg.max_grad_norm,
    )

    rollouts = RolloutStorage(
        tcfg.num_steps, tcfg.num_processes,
        envs.observation_space.spaces, envs.action_space,
        cfg.robot.network.human_node_rnn_size, cfg.robot.network.human_human_edge_rnn_size,
    )

    obs = envs.reset()
    for key in obs:
        rollouts.obs[key][0].copy_(obs[key])
    rollouts.to(device)

    # with wandb.mode=disabled this returns a no-op run, so logging below is unconditional
    run = wandb.init(
        mode=cfg.wandb.mode,
        project=cfg.wandb.project,
        entity=cfg.wandb.entity,
        group=cfg.wandb.group,
        name=os.path.basename(out_dir),
        dir=out_dir,
        config=OmegaConf.to_container(cfg, resolve=True),
    )
    run.define_metric("env_steps")
    run.define_metric("train/*", step_metric="env_steps")

    episode_rewards = deque(maxlen=100)
    start = time.time()
    num_updates = int(tcfg.num_env_steps) // tcfg.num_steps // tcfg.num_processes

    for j in range(num_updates):
        if tcfg.use_linear_lr_decay:
            network_utils.update_linear_schedule(agent.optimizer, j, num_updates, tcfg.lr)

        for step in range(tcfg.num_steps):
            with torch.no_grad():
                rollouts_obs = {key: rollouts.obs[key][step] for key in rollouts.obs}
                rollouts_hidden = {
                    key: rollouts.recurrent_hidden_states[key][step]
                    for key in rollouts.recurrent_hidden_states
                }
                value, action, action_log_prob, recurrent_hidden_states = actor_critic.act(
                    rollouts_obs, rollouts_hidden, rollouts.masks[step]
                )

            obs, reward, done, infos = envs.step(action)

            for info in infos:
                if "episode" in info:
                    episode_rewards.append(info["episode"]["r"])

            masks = torch.FloatTensor([[0.0] if d else [1.0] for d in done])
            bad_masks = torch.FloatTensor(
                [[0.0] if "bad_transition" in info else [1.0] for info in infos]
            )
            rollouts.insert(obs, recurrent_hidden_states, action, action_log_prob,
                            value, reward, masks, bad_masks)

        with torch.no_grad():
            rollouts_obs = {key: rollouts.obs[key][-1] for key in rollouts.obs}
            rollouts_hidden = {
                key: rollouts.recurrent_hidden_states[key][-1]
                for key in rollouts.recurrent_hidden_states
            }
            next_value = actor_critic.get_value(
                rollouts_obs, rollouts_hidden, rollouts.masks[-1]
            ).detach()

        rollouts.compute_returns(next_value, tcfg.use_gae, cfg.reward.gamma,
                                 tcfg.gae_lambda, tcfg.use_proper_time_limits)
        value_loss, action_loss, dist_entropy = agent.update(rollouts)
        rollouts.after_update()

        if j % tcfg.save_interval == 0 or j == num_updates - 1:
            save_path = os.path.join(out_dir, "checkpoints")
            os.makedirs(save_path, exist_ok=True)
            torch.save(actor_critic.state_dict(), os.path.join(save_path, f"{j:05d}.pt"))

        total_steps = (j + 1) * tcfg.num_processes * tcfg.num_steps
        metrics = {
            "env_steps": total_steps,
            "train/value_loss": value_loss,
            "train/action_loss": action_loss,
            "train/entropy": dist_entropy,
            "train/lr": agent.optimizer.param_groups[0]["lr"],
            "train/fps": int(total_steps / (time.time() - start)),
        }
        if episode_rewards:
            metrics["train/reward_mean"] = np.mean(episode_rewards)
            metrics["train/reward_median"] = np.median(episode_rewards)
        run.log(metrics)

        if j % tcfg.log_interval == 0 and len(episode_rewards) > 1:
            log.info(
                f"update {j}/{num_updates}, steps {total_steps}, FPS {metrics['train/fps']}, "
                f"reward mean/median {np.mean(episode_rewards):.1f}/{np.median(episode_rewards):.1f}, "
                f"entropy {dist_entropy:.4f}, value loss {value_loss:.4f}, "
                f"action loss {action_loss:.4f}"
            )

    envs.close()
    run.finish()
