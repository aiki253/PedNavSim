"""Scenario generation: initial robot/human placement and goal updates.

Uses the global numpy RNG on purpose: the env seeds it per episode (case seed) exactly
like the original CrowdNav code, so episode generation stays reproducible.
"""

import numpy as np
from numpy.linalg import norm


class CircleCrossingScenario:
    """Humans start on a circle and cross to the opposite side; the robot start/goal are
    sampled inside the arena (ported from CrowdSimVarNum.generate_robot_humans)."""

    # the env spawns/removes humans itself in this scenario
    manages_population = False

    def __init__(self, circle_radius, arena_size, discomfort_dist, randomize_attributes,
                 min_robot_goal_dist=8.0):
        self.circle_radius = circle_radius
        self.arena_size = arena_size
        self.discomfort_dist = discomfort_dist
        self.randomize_attributes = randomize_attributes
        self.min_robot_goal_dist = min_robot_goal_dist

    @classmethod
    def build(cls, config):
        return cls(
            circle_radius=config.sim.circle_radius,
            arena_size=config.sim.arena_size,
            discomfort_dist=config.reward.discomfort_dist,
            randomize_attributes=config.sim.randomize_attributes,
        )

    def spawn_robot(self, robot):
        if robot.kinematics == "unicycle":
            angle = np.random.uniform(0, np.pi * 2)
            px = self.arena_size * np.cos(angle)
            py = self.arena_size * np.sin(angle)
            while True:
                gx, gy = np.random.uniform(-self.arena_size, self.arena_size, 2)
                if np.linalg.norm([px - gx, py - gy]) >= 4:
                    break
            robot.set(px, py, gx, gy, 0, 0, np.random.uniform(0, 2 * np.pi))
        else:
            while True:
                px, py, gx, gy = np.random.uniform(-self.arena_size, self.arena_size, 4)
                if np.linalg.norm([px - gx, py - gy]) >= self.min_robot_goal_dist:
                    break
            robot.set(px, py, gx, gy, 0, 0, np.pi / 2)

    def spawn_human(self, human, robot, humans):
        """Place a (new) human on the circle, avoiding starts/goals of existing agents."""
        if self.randomize_attributes:
            human.sample_random_attributes()

        while True:
            angle = np.random.random() * np.pi * 2
            noise_range = 2
            px_noise = np.random.uniform(0, 1) * noise_range
            py_noise = np.random.uniform(0, 1) * noise_range
            px = self.circle_radius * np.cos(angle) + px_noise
            py = self.circle_radius * np.sin(angle) + py_noise
            collide = False

            for i, agent in enumerate([robot] + humans):
                # keep humans away from a unicycle robot's start to avoid unfair collisions
                if robot.kinematics == "unicycle" and i == 0:
                    min_dist = self.circle_radius / 2
                else:
                    min_dist = human.radius + agent.radius + self.discomfort_dist
                if norm((px - agent.px, py - agent.py)) < min_dist or \
                        norm((px - agent.gx, py - agent.gy)) < min_dist:
                    collide = True
                    break
            if not collide:
                break

        human.set(px, py, -px, -py, 0, 0, 0)
        return human

    def update_human_goal(self, human, robot, humans):
        """Give one human a new random goal on the circle (avoiding other agents)."""
        others = [h for h in humans if h is not human]
        while True:
            angle = np.random.random() * np.pi * 2
            v_pref = 1.0 if human.v_pref == 0 else human.v_pref
            gx_noise = (np.random.random() - 0.5) * v_pref
            gy_noise = (np.random.random() - 0.5) * v_pref
            gx = self.circle_radius * np.cos(angle) + gx_noise
            gy = self.circle_radius * np.sin(angle) + gy_noise
            collide = False

            for agent in [robot] + others:
                min_dist = human.radius + agent.radius + self.discomfort_dist
                if norm((gx - agent.px, gy - agent.py)) < min_dist or \
                        norm((gx - agent.gx, gy - agent.gy)) < min_dist:
                    collide = True
                    break
            if not collide:
                break

        human.gx = gx
        human.gy = gy
