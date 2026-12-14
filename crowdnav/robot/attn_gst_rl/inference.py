"""Inference-time policy: wraps a trained actor-critic network for single-env
evaluation (loaded by evaluate.py via the ROBOT_POLICIES table).

For models trained with the GST predictor ('graph_gst' observations) this class also
runs the predictor over a buffer of past human positions and fills the predictions into
spatial_edges — the same processing GstVecWrapper (train.py) does during training
(minus the reward shaping, which does not affect evaluation metrics).
"""

from collections import deque

import numpy as np
import torch

from crowdnav.robot.base import RobotPolicy


class AttnGstRlPolicy(RobotPolicy):
    trainable = True

    def __init__(self, time_step, network_args, obs_space, action_space, base,
                 checkpoint_path=None, obs_type="graph_gst", device="cpu",
                 gst_model_dir=None, pred_interval=1, predict_steps=5):
        super().__init__(time_step)
        from crowdnav.robot.attn_gst_rl.model import Policy

        self.obs_type = obs_type
        self.device = torch.device(device)
        self.args = network_args
        self.predict_steps = predict_steps
        self.pred_interval = pred_interval

        self.actor_critic = Policy(
            obs_space.spaces, action_space, base=base, base_kwargs=network_args
        )
        if checkpoint_path is not None:
            state_dict = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
            self.actor_critic.load_state_dict(state_dict)
        self.actor_critic.to(self.device)
        self.actor_critic.eval()
        self.actor_critic.base.nenv = 1

        self.predictor = None
        if obs_type == "graph_gst":
            if gst_model_dir is None:
                raise ValueError("obs_type 'graph_gst' requires gst_model_dir")
            from crowdnav.predictors.gst import GstPredictor

            self.predictor = GstPredictor(gst_model_dir, device=self.device)
            self.buffer_len = (self.predictor.obs_seq_len - 1) * self.pred_interval + 1

        self.max_human_num = obs_space["spatial_edges"].shape[0]
        self.last_pred_rel = None  # last predictions relative to the robot, for rendering
        self.reset()

    def reset(self):
        node_num = 1
        edge_num = self.actor_critic.base.human_num + 1
        self.rnn_hxs = {
            "human_node_rnn": torch.zeros(
                1, node_num, self.args.human_node_rnn_size, device=self.device
            ),
            "human_human_edge_rnn": torch.zeros(
                1, edge_num, self.args.human_human_edge_rnn_size, device=self.device
            ),
        }
        self.masks = torch.zeros(1, 1, device=self.device)

        if self.predictor is not None:
            self.traj_buffer = deque(
                list(-torch.ones((self.buffer_len, 1, self.max_human_num, 2), device=self.device) * 999),
                maxlen=self.buffer_len,
            )
            self.mask_buffer = deque(
                list(torch.zeros((self.buffer_len, 1, self.max_human_num, 1),
                                 dtype=torch.bool, device=self.device)),
                maxlen=self.buffer_len,
            )
        self.last_pred_rel = None

    def act(self, obs):
        obs_t = {
            key: torch.as_tensor(np.asarray(value)).unsqueeze(0).to(self.device)
            for key, value in obs.items()
        }
        if self.predictor is not None:
            obs_t = self._apply_predictions(obs_t)

        with torch.no_grad():
            _, action, _, self.rnn_hxs = self.actor_critic.act(
                obs_t, self.rnn_hxs, self.masks, deterministic=True
            )
        self.masks = torch.ones(1, 1, device=self.device)
        return action.cpu().numpy().flatten()

    def _apply_predictions(self, O):
        """Fill GST predictions into spatial_edges and sort humans by distance
        (ported from VecPretextNormalize.process_obs_rew, nenv=1, no reward shaping)."""
        O = {k: v.float() if v.dtype != torch.bool else v for k, v in O.items()}
        human_pos = O["robot_node"][:, :, :2] + O["spatial_edges"][:, :, :2]

        self.traj_buffer.append(human_pos)
        self.mask_buffer.append(O["visible_masks"].bool().unsqueeze(-1))
        in_traj = torch.stack(list(self.traj_buffer)).permute(1, 2, 0, 3)
        in_mask = torch.stack(list(self.mask_buffer)).permute(1, 2, 0, 3).float()
        in_traj = in_traj[:, :, :: self.pred_interval]
        in_mask = in_mask[:, :, :: self.pred_interval]

        out_traj, out_mask = self.predictor.forward(in_traj, in_mask)
        out_mask = out_mask.bool()

        # world frame -> robot frame, keep only mu_x, mu_y
        robot_pos = O["robot_node"][:, :, :2].unsqueeze(1)
        out_traj[:, :, :, :2] = out_traj[:, :, :, :2] - robot_pos
        out_mask_rep = out_mask.repeat(1, 1, self.predict_steps * 2)
        new_spatial_edges = out_traj[:, :, :, :2].reshape(1, self.max_human_num, -1)
        O["spatial_edges"][:, :, 2:][out_mask_rep] = new_spatial_edges[out_mask_rep]

        # sort humans by current distance to the robot
        hr_dist_cur = torch.linalg.norm(O["spatial_edges"][:, :, :2], dim=-1)
        sorted_idx = torch.argsort(hr_dist_cur, dim=1)
        O["spatial_edges"][0] = O["spatial_edges"][0][sorted_idx[0]]

        self.last_pred_rel = O["spatial_edges"][0, :, 2:].cpu().numpy()
        return O
