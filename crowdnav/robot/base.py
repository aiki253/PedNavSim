import abc


class RobotPolicy(abc.ABC):
    """Decision-making model for the robot — the object of study in this repo.

    Every robot policy (RL, MPC, reactive, ...) implements the same interface, so the
    evaluation loop is identical for all of them. The env never runs a robot policy
    internally.

    Class attributes:
      obs_type: which observation builder this policy consumes ('state', 'graph',
        'graph_pred', 'graph_gst'). The config wiring selects the env's obs builder
        to match.
      trainable: True for policies trained with the rl/ package.
    """

    obs_type = "state"
    trainable = False

    def __init__(self, time_step: float):
        self.time_step = time_step

    def reset(self):
        """Called at the start of every episode (clear internal state, RNN hidden, ...)."""

    @abc.abstractmethod
    def act(self, obs):
        """Map one observation (dict, unbatched numpy) to an action.

        Returns an ActionXY/ActionRot, or a raw np.ndarray of shape (2,) that the env
        clips according to the robot's kinematics.
        """
