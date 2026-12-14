"""Sampling-based MPC robot policy (MPPI) with a learned GST pedestrian predictor.

Same problem setup as crowdnav.robot.mppi (holonomic point-mass robot, goal progress +
collision / discomfort hinge costs, generic MPPI solver), but the humans' future
trajectories come from a pretrained Gumbel Social Transformer instead of a
constant-velocity rollout.

The policy keeps a buffer of past human positions (like AttnGstRlPolicy), runs the GST
predictor once per control step, and linearly interpolates the predicted waypoints down
to the MPPI timestep; beyond the GST horizon the last predicted segment is extrapolated.
Humans without a valid prediction (e.g. currently invisible) fall back to
constant-velocity from the belief state.

The prediction is open-loop data for the cost function: humans do not react to the
sampled robot actions, and collision avoidance stays a soft penalty (no hard
constraints). Optionally the GST predictive std inflates the per-step safety margin
(uncertainty_weight > 0), making the penalty uncertainty-aware.
"""

from collections import deque

import numpy as np
import torch

from crowdnav.envs.core.actions import ActionXY
from crowdnav.predictors.gst import GstPredictor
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


class GstMppiPolicy(RobotPolicy):
    obs_type = "state"

    def __init__(
        self,
        time_step,
        gst_model_dir: str,
        pred_interval: int = 1,
        uncertainty_weight: float = 0.0,
        gst_device: str = "cpu",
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

        # GST predicts every pred_interval sim steps (pred_timestep / time_step)
        self._gst_device = torch.device(gst_device)
        self._predictor = GstPredictor(gst_model_dir, device=self._gst_device)
        self._pred_interval = int(pred_interval)
        self._buffer_len = (self._predictor.obs_seq_len - 1) * self._pred_interval + 1
        self._uncertainty_weight = float(uncertainty_weight)
        self._traj_buffer = None
        self._mask_buffer = None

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
        self._traj_buffer = None
        self._mask_buffer = None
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
            # safety_dist is (horizon + 1, num_humans): the margin can grow with the
            # GST predictive uncertainty at each step
            collision_margin = info["safety_dist"][info["t"]].unsqueeze(0) - dist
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

    def _predict_humans(self, humans, visible, robot):
        """GST prediction for every human slot, resampled to the MPPI timestep.

        humans: (max_human_num, 5) belief states px, py, vx, vy, radius
        visible: (max_human_num,) bool
        Returns (human_traj, safety_dist) for the present humans (radius > 0):
        (horizon + 1, n, 2) and (horizon + 1, n), or (None, None) if none present.
        """
        max_n = humans.shape[0]
        present = humans[:, 4] > 0
        if not present.any():
            return None, None

        # roll the observation history buffer (invalid-filled right after reset,
        # matching the GST interface's loss-mask convention)
        if self._traj_buffer is None:
            self._traj_buffer = deque(
                [np.full((max_n, 2), -999.0, dtype=np.float32)] * self._buffer_len,
                maxlen=self._buffer_len,
            )
            self._mask_buffer = deque(
                [np.zeros(max_n, dtype=np.float32)] * self._buffer_len,
                maxlen=self._buffer_len,
            )
        self._traj_buffer.append(humans[:, :2].astype(np.float32))
        self._mask_buffer.append((visible & present).astype(np.float32))

        # (obs_seq_len, max_n, ...) subsampled at the predictor's frame interval
        hist = np.stack(self._traj_buffer)[:: self._pred_interval]
        hist_mask = np.stack(self._mask_buffer)[:: self._pred_interval]
        in_traj = (
            torch.from_numpy(hist).to(self._gst_device).permute(1, 0, 2).unsqueeze(0)
        )  # (1, max_n, obs_seq_len, 2)
        in_mask = (
            torch.from_numpy(hist_mask).to(self._gst_device).permute(1, 0).unsqueeze(0).unsqueeze(-1)
        )  # (1, max_n, obs_seq_len, 1)
        out_traj, out_mask = self._predictor.forward(in_traj, in_mask)

        pred_seq = self._predictor.pred_seq_len
        mu = out_traj[0, :, :, :2].to(self._device, self._dtype)  # (max_n, pred_seq, 2)
        sig = out_traj[0, :, :, 2:4].to(self._device, self._dtype).norm(dim=-1)
        gst_valid = (out_mask[0, :, 0].cpu().numpy() > 0) & present

        h = torch.tensor(humans, device=self._device, dtype=self._dtype)
        current = h[:, :2]

        # piecewise-linear resampling of the GST waypoints (spaced pred_interval sim
        # steps apart) to the MPPI timestep; past the last waypoint the final segment
        # extrapolates (frac > 1), so the uncertainty keeps growing there too
        knots = torch.cat([current.unsqueeze(1), mu], dim=1)  # (max_n, pred_seq + 1, 2)
        s = torch.arange(self._horizon + 1, device=self._device, dtype=self._dtype)
        s = s / self._pred_interval
        k = s.floor().long().clamp(max=pred_seq - 1)
        frac = (s - k.to(self._dtype)).view(1, -1)
        gst_traj = knots[:, k] + (knots[:, k + 1] - knots[:, k]) * frac.unsqueeze(-1)
        sig_knots = torch.cat([torch.zeros_like(sig[:, :1]), sig], dim=1)
        gst_sig = sig_knots[:, k] + (sig_knots[:, k + 1] - sig_knots[:, k]) * frac

        # constant-velocity fallback for humans the predictor cannot cover
        steps = torch.arange(
            self._horizon + 1, device=self._device, dtype=self._dtype
        ).view(1, -1, 1)
        cv_traj = current.unsqueeze(1) + h[:, 2:4].unsqueeze(1) * steps * self.time_step

        use_gst = torch.tensor(gst_valid, device=self._device).view(-1, 1, 1)
        traj = torch.where(use_gst, gst_traj, cv_traj)  # (max_n, horizon + 1, 2)
        margin = (robot[4] + h[:, 4].view(-1, 1)).expand(-1, self._horizon + 1)
        if self._uncertainty_weight > 0:
            # where() (not *) so garbage sigma of invalid rows never taints the margin
            margin = margin + self._uncertainty_weight * torch.where(
                use_gst.view(-1, 1), gst_sig, torch.zeros_like(gst_sig)
            )

        present_t = torch.tensor(present, device=self._device)
        human_traj = traj[present_t].permute(1, 0, 2)  # (horizon + 1, n, 2)
        safety_dist = margin[present_t].permute(1, 0)  # (horizon + 1, n)
        return human_traj, safety_dist

    def act(self, obs):
        # robot_node: px, py, vx, vy, radius, gx, gy, v_pref, theta
        robot = np.asarray(obs["robot_node"], dtype=np.float64)
        state = torch.tensor(robot[:2], device=self._device, dtype=self._dtype)
        goal = torch.tensor(robot[5:7], device=self._device, dtype=self._dtype)

        humans = np.asarray(obs["human_states"], dtype=np.float64)
        visible = np.asarray(obs["visible_masks"]).astype(bool)
        human_traj, safety_dist = self._predict_humans(humans, visible, robot)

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
