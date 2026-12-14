from crowdnav.pedestrian.base import PedestrianPolicy
from crowdnav.pedestrian.orca import OrcaPolicy
from crowdnav.pedestrian.playback import PlaybackPolicy
from crowdnav.pedestrian.social_force import SocialForcePolicy

# config name (pedestrian.name) -> policy class. Add new pedestrian policies here.
PEDESTRIAN_POLICIES = {
    "orca": OrcaPolicy,
    "social_force": SocialForcePolicy,
    "playback": PlaybackPolicy,
}

__all__ = [
    "PEDESTRIAN_POLICIES",
    "PedestrianPolicy",
    "OrcaPolicy",
    "PlaybackPolicy",
    "SocialForcePolicy",
]
