"""Reactive ORCA robot policy: classical planner driven by the 'state' observation.

Reuses the pedestrian ORCA implementation (the underlying algorithm is identical);
only the observation unpacking differs.
"""

import numpy as np

from crowdnav.envs.core.states import JointState
from crowdnav.pedestrian.orca import OrcaPolicy
from crowdnav.robot.base import RobotPolicy


def _joint_state_from_obs(obs) -> JointState:
    """Build a JointState from the 'state' observation, dropping padding rows
    (absent humans have radius 0)."""
    human_states = np.asarray(obs["human_states"], dtype=np.float64)
    human_states = human_states[human_states[:, 4] > 0]
    return JointState(np.asarray(obs["robot_node"], dtype=np.float64), human_states)


class OrcaRobotPolicy(RobotPolicy):
    obs_type = "state"

    def __init__(self, time_step, **orca_params):
        super().__init__(time_step)
        self._orca = OrcaPolicy(time_step, **orca_params)
        self._walls_set = False

    def reset(self):
        self._orca.sim = None
        self._walls_set = False

    def act(self, obs):
        # the wall map is static: hand it to ORCA once per episode
        if "walls" in obs and not self._walls_set:
            self._orca.set_walls(obs["walls"])
            self._walls_set = True
        return self._orca.predict(_joint_state_from_obs(obs))
