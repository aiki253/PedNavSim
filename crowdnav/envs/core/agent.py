import numpy as np
from numpy.linalg import norm

from crowdnav.envs.core.actions import ActionRot, ActionXY
from crowdnav.envs.core.states import FullState, JointState, ObservableState


class Agent:
    """Physical model of an agent (robot or human): pose, velocity, goal, kinematics.

    An Agent has no decision-making logic. Human decision-making is delegated to a
    PedestrianPolicy attached by the environment; robot actions always come from outside
    the simulator.
    """

    def __init__(self, radius, v_pref, visible, fov, kinematics="holonomic", time_step=0.25):
        self.radius = radius
        self.v_pref = v_pref
        self.visible = visible
        self.fov = np.pi * fov  # config value is in units of pi
        self.kinematics = kinematics
        self.time_step = time_step

        self.px = None
        self.py = None
        self.gx = None
        self.gy = None
        self.vx = None
        self.vy = None
        self.theta = None

    def sample_random_attributes(self):
        # uses the global numpy RNG: the env seeds it per episode case
        self.v_pref = np.random.uniform(0.5, 1.5)
        self.radius = np.random.uniform(0.3, 0.5)

    def set(self, px, py, gx, gy, vx, vy, theta, radius=None, v_pref=None):
        self.px = px
        self.py = py
        self.gx = gx
        self.gy = gy
        self.vx = vx
        self.vy = vy
        self.theta = theta
        if radius is not None:
            self.radius = radius
        if v_pref is not None:
            self.v_pref = v_pref

    # --- state accessors -------------------------------------------------

    def get_observable_state(self) -> ObservableState:
        return ObservableState(self.px, self.py, self.vx, self.vy, self.radius)

    def get_full_state(self) -> FullState:
        return FullState(
            self.px, self.py, self.vx, self.vy, self.radius,
            self.gx, self.gy, self.v_pref, self.theta,
        )

    @property
    def position(self):
        return self.px, self.py

    @property
    def goal_position(self):
        return self.gx, self.gy

    @property
    def velocity(self):
        return self.vx, self.vy

    def reached_destination(self) -> bool:
        return norm((self.px - self.gx, self.py - self.gy)) < self.radius

    # --- dynamics ---------------------------------------------------------

    def check_validity(self, action):
        if self.kinematics == "holonomic":
            assert isinstance(action, ActionXY)
        else:
            assert isinstance(action, ActionRot)

    def compute_position(self, action, delta_t):
        self.check_validity(action)
        if self.kinematics == "holonomic":
            px = self.px + action.vx * delta_t
            py = self.py + action.vy * delta_t
        else:
            # differential drive: action.r is delta theta over the time step
            epsilon = 0.0001
            if abs(action.r) < epsilon:
                R = 0
            else:
                w = action.r / delta_t
                R = action.v / w
            px = self.px - R * np.sin(self.theta) + R * np.sin(self.theta + action.r)
            py = self.py + R * np.cos(self.theta) - R * np.cos(self.theta + action.r)
        return px, py

    def step(self, action):
        """Apply an action and integrate one time step."""
        self.check_validity(action)
        self.px, self.py = self.compute_position(action, self.time_step)
        if self.kinematics == "holonomic":
            self.vx = action.vx
            self.vy = action.vy
        else:
            self.theta = (self.theta + action.r) % (2 * np.pi)
            self.vx = action.v * np.cos(self.theta)
            self.vy = action.v * np.sin(self.theta)

    def one_step_lookahead(self, pos, action):
        """Predict [px, py, vx, vy] after one holonomic step from pos, without mutating state."""
        px, py = pos
        self.check_validity(action)
        return [px + action.vx * self.time_step, py + action.vy * self.time_step,
                action.vx, action.vy]

    def heading(self) -> float:
        """Direction the agent is facing, in radians."""
        if self.kinematics == "holonomic":
            return np.arctan2(self.vy, self.vx)
        return self.theta


class Robot(Agent):
    """The robot body inside the simulator. Its actions are always supplied externally."""

    def __init__(self, radius, v_pref, visible, fov, kinematics, time_step, sensor_range):
        super().__init__(radius, v_pref, visible, fov, kinematics, time_step)
        self.sensor_range = sensor_range


class Human(Agent):
    """A pedestrian. Decision-making is delegated to an attached PedestrianPolicy."""

    def __init__(self, radius, v_pref, visible, fov, time_step, policy=None):
        # humans are always holonomic
        super().__init__(radius, v_pref, visible, fov, "holonomic", time_step)
        self.policy = policy
        self.id = None
        self.is_obstacle = False  # True if the human is a static obstacle

    def act(self, observed_states):
        """Compute an action from this human's full state and others' observable states."""
        state = JointState(self.get_full_state(), observed_states)
        return self.policy.predict(state)

    def act_joint_state(self, joint_state):
        """Compute an action from an externally assembled JointState (used for
        ground-truth future trajectory rollouts)."""
        return self.policy.predict(joint_state)
