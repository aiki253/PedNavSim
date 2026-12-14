import numpy as np

from crowdnav.envs.core.actions import ActionXY
from crowdnav.envs.core.states import JointState
from crowdnav.envs.core.walls import closest_points
from crowdnav.pedestrian.base import PedestrianPolicy


class SocialForcePolicy(PedestrianPolicy):
    """Circular-specification social force model (ported from crowd_nav/policy/social_force.py).

    A pull force relaxes the agent's velocity toward the goal; exponential push forces
    repel it from every observed agent and from the closest point of every wall.
    """

    def __init__(self, time_step, A=2.0, B=1.0, KI=1.0):
        super().__init__(time_step)
        self.A = A  # interaction strength
        self.B = B  # interaction range
        self.KI = KI  # inverse of relocation time

    def predict(self, state: JointState) -> ActionXY:
        self_state = state.self_state

        # pull force toward the goal
        delta_x = self_state.gx - self_state.px
        delta_y = self_state.gy - self_state.py
        dist_to_goal = np.sqrt(delta_x**2 + delta_y**2)
        desired_vx = (delta_x / dist_to_goal) * self_state.v_pref
        desired_vy = (delta_y / dist_to_goal) * self_state.v_pref
        curr_delta_vx = self.KI * (desired_vx - self_state.vx)
        curr_delta_vy = self.KI * (desired_vy - self_state.vy)

        # push forces from other agents
        interaction_vx = 0.0
        interaction_vy = 0.0
        for other in state.human_states:
            delta_x = self_state.px - other.px
            delta_y = self_state.py - other.py
            dist = np.sqrt(delta_x**2 + delta_y**2)
            magnitude = self.A * np.exp((self_state.radius + other.radius - dist) / self.B)
            interaction_vx += magnitude * (delta_x / dist)
            interaction_vy += magnitude * (delta_y / dist)

        # push forces from walls (same exponential law, measured to the closest point)
        if len(self.walls):
            closest = closest_points(self.walls, self_state.px, self_state.py)
            for cx, cy in closest:
                delta_x = self_state.px - cx
                delta_y = self_state.py - cy
                dist = np.sqrt(delta_x**2 + delta_y**2)
                magnitude = self.A * np.exp((self_state.radius - dist) / self.B)
                interaction_vx += magnitude * (delta_x / dist)
                interaction_vy += magnitude * (delta_y / dist)

        new_vx = self_state.vx + (curr_delta_vx + interaction_vx) * self.time_step
        new_vy = self_state.vy + (curr_delta_vy + interaction_vy) * self.time_step

        # clip speed to v_pref
        act_norm = np.linalg.norm([new_vx, new_vy])
        if act_norm > self_state.v_pref:
            return ActionXY(
                new_vx / act_norm * self_state.v_pref,
                new_vy / act_norm * self_state.v_pref,
            )
        return ActionXY(new_vx, new_vy)
