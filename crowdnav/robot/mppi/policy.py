"""Sampling-based MPC robot policy (MPPI) driven by the 'state' observation.

Wraps the generic MPPI solver with the crowd-navigation problem: holonomic
point-mass dynamics for the robot, constant-velocity prediction for the humans,
and a cost of goal progress + collision / discomfort hinge penalties.
"""

import numpy as np
import torch

from crowdnav.envs.core.actions import ActionXY
from crowdnav.robot.base import RobotPolicy
from crowdnav.robot.mppi.solver import MPPI


def _resolve_device(device: str) -> torch.device:
    """'auto' picks the best available accelerator (cuda > mps > cpu); an explicitly
    requested accelerator whose backend is unavailable falls back to cpu."""
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    resolved = torch.device(device)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    if resolved.type == "mps" and not torch.backends.mps.is_available():
        return torch.device("cpu")
    return resolved


def _wall_distance(points, walls):
    """Distance from each point (num_samples, 2) to its nearest wall segment
    (walls: (num_walls, 4) rows x0, y0, x1, y1)."""
    start = walls[:, :2].unsqueeze(0)
    seg = (walls[:, 2:] - walls[:, :2]).unsqueeze(0)
    rel = points.unsqueeze(1) - start
    frac = ((rel * seg).sum(dim=-1) / (seg * seg).sum(dim=-1)).clamp(0.0, 1.0)
    return torch.norm(rel - frac.unsqueeze(-1) * seg, dim=-1).min(dim=-1).values


class MppiPolicy(RobotPolicy):
    obs_type = "state"

    def __init__(
        self,
        time_step,
        horizon: int = 16,
        num_samples: int = 1024,
        sigma: float = 0.5,
        lambda_=1.0,
        exploration: float = 0.0,
        max_speed: float = 1.0,
        goal_weight: float = 1.0,
        collision_weight: float = 1000.0,
        discomfort_dist: float = 0.25,
        discomfort_weight: float = 10.0,
        use_sg_filter: bool = False,
        sg_window_size: int = 5,
        sg_poly_order: int = 3,
        seed: int = 42,
        device: str = "auto",
    ):
        super().__init__(time_step)
        self._device = _resolve_device(device)
        self._dtype = torch.float32
        self._horizon = horizon
        self._num_samples = num_samples
        self._max_speed = max_speed
        self._goal_weight = goal_weight
        self._collision_weight = collision_weight
        self._discomfort_dist = discomfort_dist
        self._discomfort_weight = discomfort_weight

        # visualization: the eval loop turns this on and pushes render_data to the env
        self.viz_enabled = False
        self.viz_num_samples = 10  # sampled trajectories to expose (0 = optimal only)
        self.render_data = None

        self._solver = MPPI(
            horizon=horizon,
            num_samples=num_samples,
            dim_state=2,
            dim_control=2,
            dynamics=self._dynamics,
            cost_func=self._cost,
            u_min=torch.full((2,), -max_speed),
            u_max=torch.full((2,), max_speed),
            sigmas=torch.full((2,), sigma),
            lambda_=float(lambda_) if not isinstance(lambda_, str) else lambda_,
            exploration=exploration,
            use_sg_filter=use_sg_filter,
            sg_window_size=sg_window_size,
            sg_poly_order=sg_poly_order,
            device=self._device,
            dtype=self._dtype,
            seed=seed,
        )

    def reset(self):
        self._solver.reset()
        self.render_data = None

    def _collect_render_data(self, optimal_state_seq, human_traj):
        """Overlays for rendering.render_frame: the weighted-optimal robot trajectory,
        the top-weighted sampled trajectories, and the human predictions the cost saw."""
        data = {"robot_plan": optimal_state_seq[0].cpu().numpy()}
        n = min(self.viz_num_samples, self._num_samples)
        if n > 0:
            samples, weights = self._solver.get_top_samples(n)
            data["robot_samples"] = samples.cpu().numpy()
            data["robot_sample_weights"] = weights.cpu().numpy()
        if human_traj is not None:
            data["human_pred"] = human_traj.permute(1, 0, 2).cpu().numpy()
        return data

    def _clip_speed(self, actions):
        """Scale velocity commands down to max_speed (holonomic speed limit is on the
        norm, while the solver's box bounds are per-axis)."""
        speed = actions.norm(dim=-1, keepdim=True)
        return actions * torch.clamp(self._max_speed / (speed + 1e-8), max=1.0)

    def _dynamics(self, states, actions):
        return states + self._clip_speed(actions) * self.time_step

    def _cost(self, states, actions, info):
        # states: (num_samples, 2) robot positions after info["t"] steps
        cost = self._goal_weight * torch.norm(states - info["goal"], dim=-1)

        human_traj = info["human_traj"]  # (horizon + 1, num_humans, 2) or None
        if human_traj is not None:
            # stage t scores the state after t steps; the terminal call reuses
            # t = horizon - 1, a one-step prediction mismatch we accept
            dist = torch.norm(states.unsqueeze(1) - human_traj[info["t"]].unsqueeze(0), dim=-1)
            collision_margin = info["safety_dist"] - dist
            cost = cost + self._collision_weight * torch.relu(collision_margin).sum(dim=-1)
            cost = cost + self._discomfort_weight * torch.relu(
                collision_margin + self._discomfort_dist
            ).sum(dim=-1)

        walls = info["walls"]  # (num_walls, 4) or None
        if walls is not None:
            # same hinge penalties as for humans, against the nearest wall
            wall_margin = info["robot_radius"] - _wall_distance(states, walls)
            cost = cost + self._collision_weight * torch.relu(wall_margin)
            cost = cost + self._discomfort_weight * torch.relu(
                wall_margin + self._discomfort_dist
            )
        return cost

    def act(self, obs):
        # robot_node: px, py, vx, vy, radius, gx, gy, v_pref, theta
        robot = np.asarray(obs["robot_node"], dtype=np.float64)
        state = torch.tensor(robot[:2], device=self._device, dtype=self._dtype)
        goal = torch.tensor(robot[5:7], device=self._device, dtype=self._dtype)

        # drop padding rows (absent humans have radius 0)
        humans = np.asarray(obs["human_states"], dtype=np.float64)
        humans = humans[humans[:, 4] > 0]
        if len(humans):
            h = torch.tensor(humans, device=self._device, dtype=self._dtype)
            steps = torch.arange(
                self._horizon + 1, device=self._device, dtype=self._dtype
            ).view(-1, 1, 1)
            # constant-velocity prediction: (horizon + 1, num_humans, 2)
            human_traj = h[:, :2].unsqueeze(0) + h[:, 2:4].unsqueeze(0) * steps * self.time_step
            safety_dist = robot[4] + h[:, 4]
        else:
            human_traj, safety_dist = None, None

        walls = None
        if "walls" in obs:
            walls = torch.tensor(np.asarray(obs["walls"]), device=self._device, dtype=self._dtype)

        info = {
            "goal": goal, "human_traj": human_traj, "safety_dist": safety_dist,
            "walls": walls, "robot_radius": float(robot[4]),
        }
        action_seq, optimal_state_seq = self._solver.forward(state, info)
        if self.viz_enabled:
            self.render_data = self._collect_render_data(optimal_state_seq, human_traj)
        action = self._clip_speed(action_seq[0]).cpu().numpy()
        return ActionXY(float(action[0]), float(action[1]))
