"""Episode runner for deep V-learning (port of crowd_nav/utils/explorer.py).

Adapted to the gymnasium CrowdEnv API. One semantic difference is handled here: the old
CrowdSim returned the reward for the transition just taken (evaluated after moving),
while CrowdEnv evaluates the reward at the pre-step state — i.e. rewards arrive one
step late. update_memory realigns the trajectory (drop the terminal state, shift
rewards by one) so the stored (state, value) pairs mean the same thing as in the
original implementation.
"""

import copy
import logging

import torch

from crowdnav.envs.core.info import Collision, Danger, ReachGoal, Timeout

log = logging.getLogger(__name__)


class Explorer:
    def __init__(self, env, sarl_policy, device, memory, gamma):
        self.env = env
        self.sarl_policy = sarl_policy
        self.device = device
        self.memory = memory
        self.gamma = gamma
        self.target_model = None

    def update_target_model(self, target_model):
        self.target_model = copy.deepcopy(target_model)

    def run_k_episodes(self, k, phase, policy=None, update_memory=False,
                       imitation_learning=False, episode=None):
        """Run k episodes with `policy` (the SARL policy itself if None) and optionally
        push (state, value) pairs into the replay memory. Returns aggregate episode
        statistics (rates, nav time, discounted reward, danger metrics)."""
        policy = policy or self.sarl_policy
        self.env.phase = phase
        self.sarl_policy.set_phase(phase)
        v_pref = self.env.robot.v_pref

        success, collision, timeout = 0, 0, 0
        nav_times, cumulative_rewards = [], []
        too_close, danger_dists, num_steps = 0, [], 0

        for _ in range(k):
            ob, _ = self.env.reset()
            policy.reset()
            states, rewards = [], []
            while True:
                states.append(self.sarl_policy.joint_state_from_obs(ob))
                action = policy.act(ob)
                ob, reward, terminated, truncated, info = self.env.step(action)
                rewards.append(reward)
                episode_info = info["info"]
                if isinstance(episode_info, Danger):
                    too_close += 1
                    danger_dists.append(episode_info.min_dist)
                if terminated or truncated:
                    break

            num_steps += len(states)
            if isinstance(episode_info, ReachGoal):
                success += 1
                nav_times.append(self.env.global_time)
            elif isinstance(episode_info, Collision):
                collision += 1
            elif isinstance(episode_info, Timeout):
                timeout += 1
            else:
                raise ValueError("invalid end signal from environment")

            if update_memory and isinstance(episode_info, (ReachGoal, Collision)):
                # only add successful or collision episodes to the experience set
                self.update_memory(states, rewards, v_pref, imitation_learning)

            cumulative_rewards.append(
                sum(pow(self.gamma, t * self.sarl_policy.time_step * v_pref) * reward
                    for t, reward in enumerate(rewards)))

        stats = {
            "success_rate": success / k,
            "collision_rate": collision / k,
            "timeout_rate": timeout / k,
            "nav_time": sum(nav_times) / len(nav_times) if nav_times else self.env.time_limit,
            "reward": sum(cumulative_rewards) / len(cumulative_rewards),
            "danger_freq": too_close / num_steps,
            "danger_dist": sum(danger_dists) / len(danger_dists) if danger_dists else 0,
        }

        extra = "" if episode is None else f"in episode {episode} "
        log.info(
            f"{phase.upper():<5} {extra}has success rate: {stats['success_rate']:.2f}, "
            f"collision rate: {stats['collision_rate']:.2f}, "
            f"nav time: {stats['nav_time']:.2f}, "
            f"total reward: {stats['reward']:.4f}")
        if phase in ["val", "test"]:
            log.info(f"frequency of being in danger: {stats['danger_freq']:.2f} "
                     f"and average min separation distance in danger: {stats['danger_dist']:.2f}")
        return stats

    def update_memory(self, states, rewards, v_pref, imitation_learning=False):
        # realign to the old convention: state[i] pairs with the reward evaluated after
        # acting from it (rewards[i + 1]); the terminal state itself is not stored
        states = states[:-1]
        rewards = rewards[1:]
        gamma_bar = pow(self.gamma, self.sarl_policy.time_step * v_pref)

        for i, state in enumerate(states):
            state_tensor = self.sarl_policy.transform(state)
            if imitation_learning:
                # the value of a state in IL is the cumulative discounted reward from it
                value = sum(pow(self.gamma, max(t - i, 0) * self.sarl_policy.time_step * v_pref)
                            * reward * (1 if t >= i else 0)
                            for t, reward in enumerate(rewards))
            elif i == len(states) - 1:
                value = rewards[i]  # terminal transition
            else:
                next_state_tensor = self.sarl_policy.transform(states[i + 1])
                with torch.no_grad():
                    value = rewards[i] + gamma_bar * self.target_model(
                        next_state_tensor.unsqueeze(0)).data.item()
            self.memory.push((state_tensor, torch.Tensor([value]).to(self.device)))
