"""Reward computation (ported from CrowdSimVarNum.calc_reward and CrowdSimPred.calc_reward)."""

import numpy as np
from numpy.linalg import norm

from crowdnav.envs.core.info import Collision, Danger, Nothing, ReachGoal, Timeout, WallCollision
from crowdnav.envs.core.walls import distance_to_walls


class RewardFunction:
    """Task reward with optional future-trajectory danger zone and prediction penalty.

    danger_zone: how the discomfort ("Danger") condition is defined during testing —
      'circle': distance at the current step; 'future': intrusion into humans' ground-truth
      future paths. Training always uses 'circle'.
    use_pred_penalty: add the social penalty for intruding into predicted future
      positions (used with the 'graph_pred' observation).
    """

    def __init__(self, success_reward, collision_penalty, discomfort_dist,
                 discomfort_penalty_factor, danger_zone="future", use_pred_penalty=False):
        self.success_reward = success_reward
        self.collision_penalty = collision_penalty
        self.discomfort_dist = discomfort_dist
        self.discomfort_penalty_factor = discomfort_penalty_factor
        self.danger_zone = danger_zone
        self.use_pred_penalty = use_pred_penalty

    def compute(self, env, action):
        reward, done, episode_info = self._task_reward(env, action)
        if self.use_pred_penalty:
            reward += self._pred_penalty(env)
        return reward, done, episode_info

    def _task_reward(self, env, action):
        robot = env.robot
        dmin = float("inf")
        collision = False

        for human in env.humans:
            dx = human.px - robot.px
            dy = human.py - robot.py
            closest_dist = (dx**2 + dy**2) ** 0.5 - human.radius - robot.radius
            if closest_dist < 0:
                collision = True
                break
            elif closest_dist < dmin:
                dmin = closest_dist

        # walls are physical: touching one is a collision
        wall_collision = distance_to_walls(env.walls, robot.px, robot.py) < robot.radius

        goal_radius = 0.6 if robot.kinematics == "unicycle" else robot.radius
        reaching_goal = norm(np.array(robot.position) - np.array(robot.goal_position)) < goal_radius

        # danger condition ('future' needs env.human_future_traj, which the env only
        # computes in the test phase — train and val always use 'circle')
        if self.danger_zone == "circle" or env.phase != "test":
            danger_cond = dmin < self.discomfort_dist
            min_danger_dist = 0
        else:
            # robot intrudes into the ground-truth future path of any human
            relative_pos = env.human_future_traj[1:, :, :2] - np.array([robot.px, robot.py])
            relative_dist = np.linalg.norm(relative_pos, axis=-1)
            collision_idx = relative_dist < robot.radius + env.human_radius
            danger_cond = np.any(collision_idx)
            min_danger_dist = np.amin(relative_dist[collision_idx]) if danger_cond else 0

        if env.global_time >= env.time_limit - 1:
            reward = 0
            done = True
            episode_info = Timeout()
        elif collision:
            reward = self.collision_penalty
            done = True
            episode_info = Collision()
        elif wall_collision:
            reward = self.collision_penalty
            done = True
            episode_info = WallCollision()
        elif reaching_goal:
            reward = self.success_reward
            done = True
            episode_info = ReachGoal()
        elif danger_cond:
            reward = (dmin - self.discomfort_dist) * self.discomfort_penalty_factor * env.time_step
            done = False
            episode_info = Danger(min_danger_dist)
        else:
            # potential-based progress reward
            pot_factor = 2 if robot.kinematics == "holonomic" else 3
            potential_cur = np.linalg.norm(
                np.array([robot.px, robot.py]) - np.array(robot.goal_position)
            )
            reward = pot_factor * (-abs(potential_cur) - env.potential)
            env.potential = -abs(potential_cur)
            done = False
            episode_info = Nothing()

        if robot.kinematics == "unicycle":
            # rotation and backward penalties so the robot only turns sharply when needed
            r_spin = -4.5 * action.r**2
            r_back = -2 * abs(action.v) if action.v < 0 else 0.0
            reward = reward + r_spin + r_back

        return reward, done, episode_info

    def _pred_penalty(self, env):
        """Discounted collision penalty over humans' predicted future positions."""
        relative_pos = env.human_future_traj[1:, :, :2] - np.array([env.robot.px, env.robot.py])
        collision_idx = (
            np.linalg.norm(relative_pos, axis=-1) < env.robot.radius + env.human_radius
        )  # [predict_steps, human_num]

        coefficients = 2.0 ** np.arange(2, env.predict_steps + 2).reshape((env.predict_steps, 1))
        collision_penalties = self.collision_penalty / coefficients
        reward_future = collision_idx * collision_penalties
        return np.min(reward_future)
