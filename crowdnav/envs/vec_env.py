"""Vectorized env utilities shared by all trainable robot policies.

Built on gymnasium's AsyncVectorEnv (SAME_STEP autoreset, matching the original
baselines-style behavior) plus TorchVecEnv: numpy <-> torch conversion and per-env
episode-return tracking. Method-specific wrappers (e.g. the GST prediction wrapper)
live with their method under crowdnav/robot/<method>/.
"""

import gymnasium as gym
import numpy as np
import torch

from crowdnav.envs import CrowdEnv
from crowdnav.factory import make_env_config


def make_vec_envs(cfg, num_processes, seed, phase="train"):
    env_config = make_env_config(cfg)

    def make_thunk(rank):
        def _thunk():
            env = CrowdEnv(env_config)
            env.phase = phase
            env.this_seed = seed + rank
            env.nenv = num_processes
            return env

        return _thunk

    if num_processes == 1:
        venv = gym.vector.SyncVectorEnv(
            [make_thunk(0)],
            autoreset_mode=gym.vector.AutoresetMode.SAME_STEP,
        )
    else:
        venv = gym.vector.AsyncVectorEnv(
            [make_thunk(rank) for rank in range(num_processes)],
            autoreset_mode=gym.vector.AutoresetMode.SAME_STEP,
        )
    return venv


class TorchVecEnv:
    """Converts vector-env IO to torch tensors and tracks episode returns
    (infos become a per-env list of dicts, like the original baselines API)."""

    def __init__(self, venv, device):
        self.venv = venv
        self.device = torch.device(device)
        self.num_envs = venv.num_envs
        self.observation_space = venv.single_observation_space
        self.action_space = venv.single_action_space
        self._returns = np.zeros(self.num_envs)

    def _obs_to_torch(self, obs):
        return {k: torch.as_tensor(np.asarray(v)).float().to(self.device) for k, v in obs.items()}

    def reset(self):
        obs, _ = self.venv.reset()
        self._returns[:] = 0
        return self._obs_to_torch(obs)

    def step(self, actions):
        actions = actions.cpu().numpy()
        obs, rews, terminated, truncated, infos = self.venv.step(actions)
        done = np.logical_or(terminated, truncated)

        self._returns += rews
        info_list = []
        for i in range(self.num_envs):
            info_i = {}
            if truncated[i]:
                info_i["bad_transition"] = True
            if done[i]:
                info_i["episode"] = {"r": self._returns[i]}
                self._returns[i] = 0
            info_list.append(info_i)

        obs = self._obs_to_torch(obs)
        rews = torch.as_tensor(rews).unsqueeze(1).float()
        return obs, rews, done, info_list

    def close(self):
        self.venv.close()
