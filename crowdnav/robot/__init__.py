from crowdnav.robot.attn_gst_rl import AttnGstRlPolicy
from crowdnav.robot.base import RobotPolicy
from crowdnav.robot.gst_mppi import GstMppiPolicy
from crowdnav.robot.mppi import MppiPolicy
from crowdnav.robot.orca import OrcaRobotPolicy
from crowdnav.robot.sarl import SarlPolicy
from crowdnav.robot.social_force import SocialForceRobotPolicy

# config name (robot.name) -> policy class. Add new robot policies (methods) here.
ROBOT_POLICIES = {
    "orca": OrcaRobotPolicy,
    "social_force": SocialForceRobotPolicy,
    "mppi": MppiPolicy,
    "gst_mppi": GstMppiPolicy,
    "sarl": SarlPolicy,
    "attn_gst_rl": AttnGstRlPolicy,
}

__all__ = [
    "ROBOT_POLICIES",
    "RobotPolicy",
    "OrcaRobotPolicy",
    "SocialForceRobotPolicy",
    "MppiPolicy",
    "GstMppiPolicy",
    "AttnGstRlPolicy",
    "SarlPolicy",
]
