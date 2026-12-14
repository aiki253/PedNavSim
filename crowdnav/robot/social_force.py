"""Reactive social-force robot policy: classical planner driven by the 'state'
observation.

Reuses the pedestrian social-force implementation (the underlying algorithm is
identical); only the observation unpacking differs.
"""

import numpy as np

from crowdnav.envs.core.states import JointState
from crowdnav.pedestrian.social_force import SocialForcePolicy
from crowdnav.robot.base import RobotPolicy


def _joint_state_from_obs(obs) -> JointState:
    """Build a JointState from the 'state' observation, dropping padding rows
    (absent humans have radius 0)."""
    human_states = np.asarray(obs["human_states"], dtype=np.float64)
    human_states = human_states[human_states[:, 4] > 0]
    return JointState(np.asarray(obs["robot_node"], dtype=np.float64), human_states)


class SocialForceRobotPolicy(RobotPolicy):
    obs_type = "state"

    def __init__(self, time_step, **sf_params):
        super().__init__(time_step)
        self._sf = SocialForcePolicy(time_step, **sf_params)

    def act(self, obs):
        if "walls" in obs:
            self._sf.set_walls(obs["walls"])
        return self._sf.predict(_joint_state_from_obs(obs))
