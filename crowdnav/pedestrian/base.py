import abc

import numpy as np

from crowdnav.envs.core.actions import ActionXY
from crowdnav.envs.core.states import JointState


class PedestrianPolicy(abc.ABC):
    """Decision-making model for a simulated pedestrian.

    Pedestrian policies are part of the environment: the env calls predict() for every
    human at every step. They are deliberately independent from robot policies.
    """

    def __init__(self, time_step: float):
        self.time_step = time_step
        # static wall segments (num_walls, 4): x0, y0, x1, y1; empty = open space
        self.walls = np.zeros((0, 4))

    def set_walls(self, walls):
        """Tell the policy about the static walls of the scene (the env calls this
        once per pedestrian when the scenario has walls)."""
        self.walls = np.asarray(walls, dtype=np.float64).reshape(-1, 4)

    @abc.abstractmethod
    def predict(self, state: JointState) -> ActionXY:
        """Compute the pedestrian's next action (humans are always holonomic)."""
