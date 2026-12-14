import numpy as np
import rvo2

from crowdnav.envs.core.actions import ActionXY
from crowdnav.envs.core.states import JointState
from crowdnav.pedestrian.base import PedestrianPolicy


class OrcaPolicy(PedestrianPolicy):
    """Optimal Reciprocal Collision Avoidance, backed by the RVO2 library.

    Ported from crowd_nav/policy/orca.py; the ego agent moves toward its goal at v_pref
    while reciprocally avoiding all observed agents. Observed agents are assumed to hold
    their current velocity (their preferred velocity is unknown, so it is set to zero).
    """

    def __init__(
        self,
        time_step,
        neighbor_dist=10.0,
        safety_space=0.15,
        time_horizon=5.0,
        time_horizon_obst=5.0,
        max_speed=1.0,
    ):
        super().__init__(time_step)
        self.neighbor_dist = neighbor_dist
        self.safety_space = safety_space
        self.time_horizon = time_horizon
        self.time_horizon_obst = time_horizon_obst
        self.max_speed = max_speed
        self.sim = None

    def set_walls(self, walls):
        super().set_walls(walls)
        self.sim = None  # obstacles are baked into the RVO2 simulator: rebuild it

    def predict(self, state: JointState) -> ActionXY:
        self_state = state.self_state
        max_neighbors = len(state.human_states)
        params = (self.neighbor_dist, max_neighbors, self.time_horizon, self.time_horizon_obst)

        # the RVO2 simulator cannot change its agent count after creation
        if self.sim is not None and self.sim.getNumAgents() != len(state.human_states) + 1:
            del self.sim
            self.sim = None

        if self.sim is None:
            self.sim = rvo2.PyRVOSimulator(self.time_step, *params, self_state.radius, self.max_speed)
            self.sim.addAgent(
                (self_state.px, self_state.py), *params,
                self_state.radius + 0.01 + self.safety_space,
                self_state.v_pref, (self_state.vx, self_state.vy),
            )
            for human_state in state.human_states:
                self.sim.addAgent(
                    (human_state.px, human_state.py), *params,
                    human_state.radius + 0.01 + self.safety_space,
                    self.max_speed, (human_state.vx, human_state.vy),
                )
            # static walls: each segment is a two-vertex RVO2 obstacle
            for x0, y0, x1, y1 in self.walls:
                self.sim.addObstacle([(x0, y0), (x1, y1)])
            if len(self.walls):
                self.sim.processObstacles()
        else:
            self.sim.setAgentPosition(0, (self_state.px, self_state.py))
            self.sim.setAgentVelocity(0, (self_state.vx, self_state.vy))
            for i, human_state in enumerate(state.human_states):
                self.sim.setAgentPosition(i + 1, (human_state.px, human_state.py))
                self.sim.setAgentVelocity(i + 1, (human_state.vx, human_state.vy))

        # preferred velocity: unit vector toward the goal
        velocity = np.array((self_state.gx - self_state.px, self_state.gy - self_state.py))
        speed = np.linalg.norm(velocity)
        pref_vel = velocity / speed if speed > 1 else velocity

        self.sim.setAgentPrefVelocity(0, tuple(pref_vel))
        for i in range(len(state.human_states)):
            # goal positions of other agents are unknown
            self.sim.setAgentPrefVelocity(i + 1, (0, 0))

        self.sim.doStep()
        return ActionXY(*self.sim.getAgentVelocity(0))
