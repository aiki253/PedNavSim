"""Inference interface for the Gumbel Social Transformer trajectory predictor.

Ported from gst_updated/scripts/wrapper/crowd_nav_interface_parallel.py (inference only;
training a GST model lives in https://github.com/tedhuang96/gst).
"""

import pickle
from os.path import isdir, join

import torch

from crowdnav.predictors.gst_model.st_model import st_model

INVALID_VALUE = -999.0


def _seq_to_graph(seq_, seq_rel):
    """seq_, seq_rel: (n_env, num_peds, 2, obs_seq_len) ->
    V (n_env, obs_seq_len, num_peds, 2), A (n_env, obs_seq_len, num_peds, num_peds, 2)."""
    V = seq_rel.permute(0, 3, 1, 2)
    seq_permute = seq_.permute(0, 3, 1, 2)
    A = seq_permute.unsqueeze(3) - seq_permute.unsqueeze(2)
    return V, A


class GstPredictor:
    """Loads a pretrained GST checkpoint and predicts future pedestrian trajectories."""

    def __init__(self, model_dir, device):
        if not isdir(model_dir):
            raise RuntimeError(
                f"GST model directory not found: {model_dir} "
                "(run ./scripts/download_models.sh to fetch the pretrained predictor)"
            )
        checkpoint_dir = join(model_dir, "checkpoint")
        with open(join(checkpoint_dir, "args.pickle"), "rb") as f:
            self.args = pickle.load(f)

        self.device = device
        self.obs_seq_len = self.args.obs_seq_len
        self.pred_seq_len = self.args.pred_seq_len

        self.model = st_model(self.args, device=device).to(device)
        checkpoint = torch.load(
            join(checkpoint_dir, f"epoch_{self.args.num_epochs}.pt"),
            map_location=device, weights_only=False,
        )
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

    @torch.no_grad()
    def forward(self, input_traj, input_binary_mask):
        """Predict future trajectories.

        input_traj: (n_env, num_peds, obs_seq_len, 2) absolute positions
        input_binary_mask: (n_env, num_peds, obs_seq_len, 1) 1 where observed

        Returns:
          output_traj: (n_env, num_peds, pred_seq_len, 5) [mu_x, mu_y, sigma_x, sigma_y, corr]
          output_binary_mask: (n_env, num_peds, 1) 1 where the prediction is valid
        """
        obs_traj = input_traj.permute(0, 1, 3, 2)  # (n_env, num_peds, 2, obs_seq_len)
        n_env, num_peds = obs_traj.shape[:2]

        loss_mask_obs = input_binary_mask[:, :, :, 0]  # (n_env, num_peds, obs_seq_len)
        loss_mask_rel_obs = loss_mask_obs[:, :, :-1] * loss_mask_obs[:, :, -1:]
        loss_mask_rel_obs = torch.cat((loss_mask_obs[:, :, :1], loss_mask_rel_obs), dim=2)
        loss_mask_rel_pred = (
            torch.ones((n_env, num_peds, self.pred_seq_len), device=self.device)
            * loss_mask_rel_obs[:, :, -1:]
        )
        loss_mask_rel = torch.cat((loss_mask_rel_obs, loss_mask_rel_pred), dim=2)
        loss_mask_pred = loss_mask_rel_pred

        loss_mask_rel_obs_permute = loss_mask_rel_obs.permute(0, 2, 1).reshape(
            n_env * self.obs_seq_len, num_peds
        )
        attn_mask_obs = torch.bmm(
            loss_mask_rel_obs_permute.unsqueeze(2), loss_mask_rel_obs_permute.unsqueeze(1)
        ).reshape(n_env, self.obs_seq_len, num_peds, num_peds)

        obs_traj_rel = obs_traj[:, :, :, 1:] - obs_traj[:, :, :, :-1]
        obs_traj_rel = torch.cat(
            (torch.zeros(n_env, num_peds, 2, 1, device=self.device), obs_traj_rel), dim=3
        )
        obs_traj_rel = INVALID_VALUE * torch.ones_like(obs_traj_rel) * (
            1 - loss_mask_rel_obs.unsqueeze(2)
        ) + obs_traj_rel * loss_mask_rel_obs.unsqueeze(2)

        v_obs, A_obs = _seq_to_graph(obs_traj, obs_traj_rel)

        v_obs = v_obs.to(self.device)
        A_obs = A_obs.to(self.device)
        attn_mask_obs = attn_mask_obs.to(self.device)
        loss_mask_rel = loss_mask_rel.to(self.device)
        gaussian_params_pred, _, _ = self.model(
            v_obs, A_obs, attn_mask_obs, loss_mask_rel,
            tau=0.03, hard=True, sampling=False, device=self.device,
        )

        # accumulate per-step displacements into absolute positions and uncertainties
        mu, sx, sy, corr = gaussian_params_pred
        mu = mu.cumsum(1)
        sx_squared_cumsum = (sx**2.0).cumsum(1)
        sy_squared_cumsum = (sy**2.0).cumsum(1)
        corr_sx_sy_cumsum = (corr * sx * sy).cumsum(1)
        sx_cumsum = sx_squared_cumsum ** (1.0 / 2)
        sy_cumsum = sy_squared_cumsum ** (1.0 / 2)
        corr_cumsum = corr_sx_sy_cumsum / (sx_cumsum * sy_cumsum)

        mu_cumsum = mu.detach().to(self.device) + obs_traj.permute(0, 3, 1, 2)[:, -1:]
        pred_mask = loss_mask_pred.permute(0, 2, 1).unsqueeze(-1)
        mu_cumsum = mu_cumsum * pred_mask + INVALID_VALUE * (1 - pred_mask)

        output_traj = torch.cat(
            (mu_cumsum, sx_cumsum, sy_cumsum, corr_cumsum), dim=3
        ).permute(0, 2, 1, 3)  # (n_env, num_peds, pred_seq_len, 5)
        output_binary_mask = loss_mask_pred[:, :, :1].detach()
        return output_traj, output_binary_mask
