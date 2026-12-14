"""SARL robot policy: one-step-lookahead action selection over a learned value network.

Refer: CrowdNav (Chen et al., ICRA 2019): https://github.com/vita-epfl/CrowdNav
  Copyright (c) 2018 VITA lab at EPFL (MIT) — see THIRD-PARTY-NOTICES.md

Port of the original CrowdNav CADRL/MultiHumanRL/SARL policy stack
(crowd_nav/policy/{cadrl,multi_human_rl,sarl}.py) onto the RobotPolicy interface.
The action space construction, state rotation, occupancy maps, and value-based action
selection are copied unchanged; what changed:

- consumes the 'state' observation dict instead of the env's JointState (padding rows
  are replaced with the far-away dummy human, so tensor shapes are fixed),
- never queries the env: humans are propagated with constant velocity and the reward
  is estimated internally (the old `query_env = false` path), using THIS repo's reward
  function (success/collision/discomfort constants plus the potential-based progress
  term) instead of the old hard-coded one,
- epsilon-greedy exploration is controlled by set_phase/set_epsilon as before, but the
  policy no longer stores last_state (the trainer keeps its own trajectory).
"""

import itertools

import numpy as np
import torch

from crowdnav.envs.core.actions import ActionRot, ActionXY
from crowdnav.envs.core.states import FullState, JointState, ObservableState
from crowdnav.robot.base import RobotPolicy
from crowdnav.robot.sarl.network import ValueNetwork

# observable state of an absent / undetected human (matches the env's belief padding)
DUMMY_HUMAN = (15.0, 15.0, 0.0, 0.0, 0.3)


class SarlPolicy(RobotPolicy):
    obs_type = "state"
    trainable = True

    # rotated joint state: dg, v_pref, theta, radius, vx, vy + px1, py1, vx1, vy1, radius1, da, radius_sum
    self_state_dim = 6
    human_state_dim = 7
    joint_state_dim = self_state_dim + human_state_dim

    def __init__(self, time_step, network, reward, gamma=0.9, kinematics="holonomic",
                 speed_samples=5, rotation_samples=16, checkpoint=None, device="cpu"):
        super().__init__(time_step)
        self.kinematics = kinematics
        self.gamma = gamma
        self.speed_samples = speed_samples
        self.rotation_samples = rotation_samples
        self.device = torch.device(device)

        self.success_reward = reward["success_reward"]
        self.collision_penalty = reward["collision_penalty"]
        self.discomfort_dist = reward["discomfort_dist"]
        self.discomfort_penalty_factor = reward["discomfort_penalty_factor"]

        self.with_om = network["with_om"]
        self.cell_num = network["cell_num"]
        self.cell_size = network["cell_size"]
        self.om_channel_size = network["om_channel_size"]
        self.model = ValueNetwork(
            self.input_dim(), self.self_state_dim,
            network["mlp1_dims"], network["mlp2_dims"], network["mlp3_dims"],
            network["attention_dims"], network["with_global_state"],
            self.cell_size, self.cell_num,
        ).to(self.device)
        if checkpoint is not None:
            state_dict = torch.load(checkpoint, map_location=self.device, weights_only=True)
            self.model.load_state_dict(state_dict)

        self.phase = "test"
        self.epsilon = None
        self.action_space = None
        self.action_values = None

    def input_dim(self):
        return self.joint_state_dim + (self.cell_num**2 * self.om_channel_size if self.with_om else 0)

    def set_phase(self, phase):
        self.phase = phase

    def set_epsilon(self, epsilon):
        self.epsilon = epsilon

    def get_attention_weights(self):
        return self.model.attention_weights

    # ------------------------------------------------------------------
    # RobotPolicy interface
    # ------------------------------------------------------------------

    def act(self, obs):
        return self.predict(self.joint_state_from_obs(obs))

    @staticmethod
    def joint_state_from_obs(obs) -> JointState:
        """Build a JointState from the 'state' observation, replacing padding rows
        (absent humans have radius 0) with the far-away dummy so the number of humans —
        and hence the network input shape — is constant."""
        human_states = np.array(obs["human_states"], dtype=np.float64)
        human_states[human_states[:, 4] <= 0] = DUMMY_HUMAN
        return JointState(np.asarray(obs["robot_node"], dtype=np.float64), human_states)

    # ------------------------------------------------------------------
    # value-based action selection (port of MultiHumanRL.predict, query_env=False)
    # ------------------------------------------------------------------

    def predict(self, state: JointState):
        self_state = state.self_state
        if np.linalg.norm((self_state.gx - self_state.px, self_state.gy - self_state.py)) < self_state.radius:
            return ActionXY(0, 0) if self.kinematics == "holonomic" else ActionRot(0, 0)
        if self.action_space is None:
            self.build_action_space(self_state.v_pref)

        if self.phase == "train" and self.epsilon is None:
            raise AttributeError("epsilon has to be set in training phase")
        if self.phase == "train" and np.random.random() < self.epsilon:
            return self.action_space[np.random.choice(len(self.action_space))]

        # human propagation (and hence the occupancy maps) is independent of the
        # robot's action, so compute it once and evaluate all actions in ONE batched
        # forward pass — numerically the same values as the original per-action loop,
        # but a single CPU<->GPU round trip per step instead of one per action
        next_human_states = [
            self.propagate(human_state, ActionXY(human_state.vx, human_state.vy))
            for human_state in state.human_states
        ]
        rewards = []
        rotated_inputs = []
        for action in self.action_space:
            next_self_state = self.propagate(self_state, action)
            rewards.append(self.estimate_reward(self_state, next_self_state, next_human_states))
            batch_next_states = torch.cat(
                [torch.Tensor([next_self_state + next_human_state])
                 for next_human_state in next_human_states], dim=0)
            rotated_inputs.append(self.rotate(batch_next_states))
        batch_input = torch.stack(rotated_inputs).to(self.device)
        if self.with_om:
            occupancy_maps = self.build_occupancy_maps(next_human_states).unsqueeze(0)
            batch_input = torch.cat(
                [batch_input, occupancy_maps.expand(len(rotated_inputs), -1, -1).to(self.device)],
                dim=2)
        with torch.no_grad():
            next_state_values = self.model(batch_input).squeeze(1)
        gamma_bar = pow(self.gamma, self.time_step * self_state.v_pref)
        self.action_values = [
            reward + gamma_bar * next_value
            for reward, next_value in zip(rewards, next_state_values.tolist(), strict=True)]
        if np.all(np.isnan(self.action_values)):
            raise ValueError("value network is not well trained")
        # first non-NaN maximum, matching the original loop's strict-greater update
        return self.action_space[int(np.nanargmax(self.action_values))]

    def build_action_space(self, v_pref):
        """Exponentially spaced speeds x uniformly spaced rotations, plus the stop action."""
        holonomic = self.kinematics == "holonomic"
        speeds = [(np.exp((i + 1) / self.speed_samples) - 1) / (np.e - 1) * v_pref
                  for i in range(self.speed_samples)]
        if holonomic:
            rotations = np.linspace(0, 2 * np.pi, self.rotation_samples, endpoint=False)
        else:
            rotations = np.linspace(-np.pi / 4, np.pi / 4, self.rotation_samples)

        action_space = [ActionXY(0, 0) if holonomic else ActionRot(0, 0)]
        for rotation, speed in itertools.product(rotations, speeds):
            if holonomic:
                action_space.append(ActionXY(speed * np.cos(rotation), speed * np.sin(rotation)))
            else:
                action_space.append(ActionRot(speed, rotation))
        self.action_space = action_space

    def propagate(self, state, action):
        if isinstance(state, ObservableState):
            next_px = state.px + action.vx * self.time_step
            next_py = state.py + action.vy * self.time_step
            return ObservableState(next_px, next_py, action.vx, action.vy, state.radius)
        elif isinstance(state, FullState):
            if self.kinematics == "holonomic":
                next_px = state.px + action.vx * self.time_step
                next_py = state.py + action.vy * self.time_step
                return FullState(next_px, next_py, action.vx, action.vy, state.radius,
                                 state.gx, state.gy, state.v_pref, state.theta)
            else:
                next_theta = state.theta + action.r
                next_vx = action.v * np.cos(next_theta)
                next_vy = action.v * np.sin(next_theta)
                next_px = state.px + next_vx * self.time_step
                next_py = state.py + next_vy * self.time_step
                return FullState(next_px, next_py, next_vx, next_vy, state.radius,
                                 state.gx, state.gy, state.v_pref, next_theta)
        raise ValueError("state type error")

    def estimate_reward(self, cur_self_state, next_self_state, next_human_states):
        """One-step reward estimate matching this repo's RewardFunction evaluated at the
        propagated next state (collision / success / discomfort / potential progress)."""
        dmin = float("inf")
        collision = False
        for human in next_human_states:
            dist = (np.linalg.norm((next_self_state.px - human.px, next_self_state.py - human.py))
                    - next_self_state.radius - human.radius)
            if dist < 0:
                collision = True
                break
            if dist < dmin:
                dmin = dist

        goal = np.array((next_self_state.gx, next_self_state.gy))
        next_dist_to_goal = np.linalg.norm((next_self_state.px, next_self_state.py) - goal)
        goal_radius = 0.6 if self.kinematics == "unicycle" else next_self_state.radius

        if collision:
            return self.collision_penalty
        if next_dist_to_goal < goal_radius:
            return self.success_reward
        if dmin < self.discomfort_dist:
            return (dmin - self.discomfort_dist) * self.discomfort_penalty_factor * self.time_step
        pot_factor = 2 if self.kinematics == "holonomic" else 3
        cur_dist_to_goal = np.linalg.norm((cur_self_state.px, cur_self_state.py) - goal)
        return pot_factor * (cur_dist_to_goal - next_dist_to_goal)

    # ------------------------------------------------------------------
    # state transforms (ports of MultiHumanRL.transform / CADRL.rotate)
    # ------------------------------------------------------------------

    def transform(self, state: JointState):
        """JointState -> value network input of shape (# humans, rotated state length)."""
        state_tensor = torch.cat(
            [torch.Tensor([state.self_state + human_state]).to(self.device)
             for human_state in state.human_states], dim=0)
        if self.with_om:
            occupancy_maps = self.build_occupancy_maps(state.human_states)
            return torch.cat([self.rotate(state_tensor), occupancy_maps.to(self.device)], dim=1)
        return self.rotate(state_tensor)

    def rotate(self, state):
        """Transform the coordinate to agent-centric.
        Input state tensor is of size (batch_size, state_length)."""
        # 'px', 'py', 'vx', 'vy', 'radius', 'gx', 'gy', 'v_pref', 'theta', 'px1', 'py1', 'vx1', 'vy1', 'radius1'
        #  0     1      2     3      4        5     6      7         8       9     10      11     12       13
        batch = state.shape[0]
        dx = (state[:, 5] - state[:, 0]).reshape((batch, -1))
        dy = (state[:, 6] - state[:, 1]).reshape((batch, -1))
        rot = torch.atan2(state[:, 6] - state[:, 1], state[:, 5] - state[:, 0])

        dg = torch.norm(torch.cat([dx, dy], dim=1), 2, dim=1, keepdim=True)
        v_pref = state[:, 7].reshape((batch, -1))
        vx = (state[:, 2] * torch.cos(rot) + state[:, 3] * torch.sin(rot)).reshape((batch, -1))
        vy = (state[:, 3] * torch.cos(rot) - state[:, 2] * torch.sin(rot)).reshape((batch, -1))

        radius = state[:, 4].reshape((batch, -1))
        if self.kinematics == "unicycle":
            theta = (state[:, 8] - rot).reshape((batch, -1))
        else:
            # set theta to be zero since it's not used
            theta = torch.zeros_like(v_pref)
        vx1 = (state[:, 11] * torch.cos(rot) + state[:, 12] * torch.sin(rot)).reshape((batch, -1))
        vy1 = (state[:, 12] * torch.cos(rot) - state[:, 11] * torch.sin(rot)).reshape((batch, -1))
        px1 = (state[:, 9] - state[:, 0]) * torch.cos(rot) + (state[:, 10] - state[:, 1]) * torch.sin(rot)
        px1 = px1.reshape((batch, -1))
        py1 = (state[:, 10] - state[:, 1]) * torch.cos(rot) - (state[:, 9] - state[:, 0]) * torch.sin(rot)
        py1 = py1.reshape((batch, -1))
        radius1 = state[:, 13].reshape((batch, -1))
        radius_sum = radius + radius1
        da = torch.norm(torch.cat([(state[:, 0] - state[:, 9]).reshape((batch, -1)),
                                   (state[:, 1] - state[:, 10]).reshape((batch, -1))], dim=1),
                        2, dim=1, keepdim=True)
        return torch.cat([dg, v_pref, theta, radius, vx, vy, px1, py1, vx1, vy1, radius1, da, radius_sum], dim=1)

    def build_occupancy_maps(self, human_states):
        """:return: tensor of shape (# humans, cell_num ** 2 * om_channel_size)"""
        occupancy_maps = []
        for human in human_states:
            other_humans = np.concatenate(
                [np.array([(other.px, other.py, other.vx, other.vy)])
                 for other in human_states if other != human], axis=0)
            other_px = other_humans[:, 0] - human.px
            other_py = other_humans[:, 1] - human.py
            # new x-axis is in the direction of human's velocity
            human_velocity_angle = np.arctan2(human.vy, human.vx)
            other_human_orientation = np.arctan2(other_py, other_px)
            rotation = other_human_orientation - human_velocity_angle
            distance = np.linalg.norm([other_px, other_py], axis=0)
            other_px = np.cos(rotation) * distance
            other_py = np.sin(rotation) * distance

            # compute indices of humans in the grid
            other_x_index = np.floor(other_px / self.cell_size + self.cell_num / 2)
            other_y_index = np.floor(other_py / self.cell_size + self.cell_num / 2)
            other_x_index[other_x_index < 0] = float("-inf")
            other_x_index[other_x_index >= self.cell_num] = float("-inf")
            other_y_index[other_y_index < 0] = float("-inf")
            other_y_index[other_y_index >= self.cell_num] = float("-inf")
            grid_indices = self.cell_num * other_y_index + other_x_index
            occupancy_map = np.isin(range(self.cell_num**2), grid_indices)
            if self.om_channel_size == 1:
                occupancy_maps.append([occupancy_map.astype(int)])
            else:
                # calculate relative velocity for other agents
                other_human_velocity_angles = np.arctan2(other_humans[:, 3], other_humans[:, 2])
                rotation = other_human_velocity_angles - human_velocity_angle
                speed = np.linalg.norm(other_humans[:, 2:4], axis=1)
                other_vx = np.cos(rotation) * speed
                other_vy = np.sin(rotation) * speed
                dm = [list() for _ in range(self.cell_num**2 * self.om_channel_size)]
                for i, index in np.ndenumerate(grid_indices):
                    if index in range(self.cell_num**2):
                        if self.om_channel_size == 2:
                            dm[2 * int(index)].append(other_vx[i])
                            dm[2 * int(index) + 1].append(other_vy[i])
                        elif self.om_channel_size == 3:
                            dm[3 * int(index)].append(1)
                            dm[3 * int(index) + 1].append(other_vx[i])
                            dm[3 * int(index) + 2].append(other_vy[i])
                        else:
                            raise NotImplementedError
                for i in range(len(dm)):
                    dm[i] = sum(dm[i]) / len(dm[i]) if len(dm[i]) != 0 else 0
                occupancy_maps.append([dm])

        return torch.from_numpy(np.concatenate(occupancy_maps, axis=0)).float()
