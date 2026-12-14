"""attn_gst_rl: intention-aware crowd navigation with an attention-based interaction
graph and GST trajectory prediction (CrowdNav++, Liu et al., ICRA 2023).

Self-contained method package: networks (model/srnn_model/attn_srnn/distributions),
PPO trainer (train.py, ppo.py, storage.py), and the inference-time policy
(inference.py). Shared code is limited to envs/, predictors/ and the RobotPolicy
interface. New methods should start as a copy of a package like this one.
"""

from crowdnav.robot.attn_gst_rl.inference import AttnGstRlPolicy

__all__ = ["AttnGstRlPolicy"]
