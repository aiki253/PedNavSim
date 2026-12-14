"""Passing scenario: bidirectional pedestrian flow in a long horizontal corridor.

Pedestrians walk along the corridor in both directions (+x and -x) and pass each other;
the robot travels along the same corridor from one side to the other.

Layout (corridor frame: s = along the corridor, t = across it):
  - pedestrians live on s in [-corridor_length/2, +corridor_length/2],
    t in [-corridor_width/2, +corridor_width/2];
  - a pedestrian of direction d (+1 / -1) walks from the end s = -d*L/2 to the end
    s = +d*L/2. At reset the crowd is spread uniformly along the corridor so both flows
    are already developed; a pedestrian that crosses its exit line (s = +d*L/2) leaves
    and a new one of the same flow enters at once (constant population, steady flow).
    The goal point itself lies GOAL_OVERSHOOT meters beyond the exit line, so
    pedestrians walk out at full speed instead of slowing down around goal points;
  - a new pedestrian enters from the entrance buffer just outside its flow's start end
    (s between -d*L/2 and -d*(L/2 + entrance_depth)). The opposing flow has already
    left at that line, so the buffer only ever holds pedestrians walking in. If the
    buffer is momentarily full, the newcomer queues in the next band of the same depth
    further out;
  - the robot start/goal sit at s = -/+ robot_travel/2, well inside the pedestrian
    corridor, so pedestrians never appear or vanish right at the robot's start or goal.

The corridor has physical walls along both sides (see `walls`), running on past both
corridor ends so that nothing can go around them: pedestrians avoid them and cannot
pass through, and a robot touching a wall ends the episode as a collision. Agents are
placed at least WALL_CLEARANCE away from the walls.

The scenario manages the population itself (manages_population = True) because the env's
built-in respawn cannot distinguish "initial placement along the corridor" from
"re-entering through the entrance".

Uses the global numpy RNG on purpose: the env seeds it per episode (case seed), so
episode generation stays reproducible.
"""

import numpy as np
from numpy.linalg import norm

# placement attempts before giving up (the corridor is too crowded for human_num)
MAX_PLACEMENT_TRIES = 10000
# placement attempts per entrance band, and bands tried, when a pedestrian enters
ENTRANCE_TRIES_PER_BAND = 200
MAX_ENTRANCE_BANDS = 50
# agents start (and pedestrian goals lie) at least this far (m) off the walls
WALL_CLEARANCE = 0.2
# pedestrian goals sit this far (m) beyond the exit line of their flow
GOAL_OVERSHOOT = 2.0


class PassingScenario:
    """Two opposing pedestrian flows in one corridor along the x axis."""

    # the scenario places, removes and re-inserts pedestrians itself
    manages_population = True

    # corridor axes carrying pedestrian flows (0 = along x, 1 = along y); every axis
    # carries both directions. The crossing scenario overrides this with (0, 1).
    axes = (0,)

    def __init__(self, corridor_length, corridor_width, robot_travel, entrance_depth,
                 robot_spawn_clearance, discomfort_dist, randomize_attributes):
        if not 0 < robot_travel < corridor_length:
            raise ValueError(
                f"sim.robot_travel ({robot_travel}) must be in (0, sim.corridor_length "
                f"= {corridor_length}) so the robot start/goal lie inside the corridor"
            )
        if entrance_depth <= 0:
            raise ValueError(f"sim.entrance_depth ({entrance_depth}) must be positive")
        self.corridor_length = corridor_length
        self.corridor_width = corridor_width
        self.robot_travel = robot_travel
        self.entrance_depth = entrance_depth
        self.robot_spawn_clearance = robot_spawn_clearance
        self.discomfort_dist = discomfort_dist
        self.randomize_attributes = randomize_attributes

    @classmethod
    def build(cls, config):
        sim = config.sim
        if config.pedestrian.name == "playback":
            raise ValueError(
                f"the {sim.scenario} scenario simulates its pedestrians; playback "
                "pedestrians have no recorded track here (use pedestrian=orca or "
                "pedestrian=social_force)"
            )
        if sim.human_num_range != 0:
            raise ValueError(
                f"the {sim.scenario} scenario keeps a constant population of "
                "sim.human_num pedestrians; set sim.human_num_range=0"
            )
        return cls(
            corridor_length=sim.corridor_length,
            corridor_width=sim.corridor_width,
            robot_travel=sim.robot_travel,
            entrance_depth=sim.entrance_depth,
            robot_spawn_clearance=sim.robot_spawn_clearance,
            discomfort_dist=config.reward.discomfort_dist,
            randomize_attributes=sim.randomize_attributes,
        )

    # --- geometry -----------------------------------------------------------

    @staticmethod
    def _to_xy(axis, s, t):
        """Corridor frame (s along, t across) -> world (x, y)."""
        return (s, t) if axis == 0 else (t, s)

    def _sample_lateral(self, radius):
        half = self.corridor_width / 2 - radius - WALL_CLEARANCE
        if half <= 0:
            raise ValueError(
                f"sim.corridor_width ({self.corridor_width}) is too narrow for an agent "
                f"of radius {radius}"
            )
        return np.random.uniform(-half, half)

    def _sample_flow(self):
        axis = self.axes[np.random.randint(len(self.axes))]
        direction = 1 if np.random.random() < 0.5 else -1
        return axis, direction

    # --- env hooks ------------------------------------------------------------

    def spawn_robot(self, robot):
        """The robot traverses one corridor end to end (random corridor and direction)."""
        axis, direction = self._sample_flow()
        t = self._sample_lateral(robot.radius)
        px, py = self._to_xy(axis, -direction * self.robot_travel / 2, t)
        gx, gy = self._to_xy(axis, direction * self.robot_travel / 2, t)
        theta = np.arctan2(gy - py, gx - px)  # face the goal
        robot.set(px, py, gx, gy, 0, 0, theta)

    def spawn_initial_humans(self, env):
        """Spread sim.human_num pedestrians along the corridor(s). Called by env.reset."""
        humans = []
        half = self.corridor_length / 2
        for i in range(env.base_human_num):
            human = env._make_human()
            if self.randomize_attributes:
                human.sample_random_attributes()
            axis, direction = self._sample_flow()
            # keep the robot's start clear: nobody starts right in front of it
            placed = self._place(
                human, axis, direction, (-half, half), env.robot, humans,
                robot_clearance=self.robot_spawn_clearance, tries=MAX_PLACEMENT_TRIES,
            )
            if not placed:
                raise RuntimeError(
                    f"no collision-free spot for pedestrian {i} after "
                    f"{MAX_PLACEMENT_TRIES} tries; the corridor is too crowded — lower "
                    "sim.human_num or enlarge sim.corridor_length / sim.corridor_width"
                )
            human.id = i
            humans.append(human)
        return humans

    def sync_population(self, env):
        """A pedestrian that crossed its exit line leaves; a new one of the same flow
        enters through that flow's entrance. Called by env.step after the world has
        advanced."""
        half = self.corridor_length / 2
        for i, human in enumerate(env.humans):
            axis, direction = human.flow
            s = human.px if axis == 0 else human.py
            if direction * s < half:
                continue
            new_human = env._make_human()
            if self.randomize_attributes:
                new_human.sample_random_attributes()
            others = [h for h in env.humans if h is not human]
            self._enter(new_human, axis, direction, env.robot, others)
            new_human.id = human.id
            env.humans[i] = new_human
        env.human_num = len(env.humans)

    def _enter(self, human, axis, direction, robot, others):
        """Put `human` into its flow's entrance buffer (band 0, just outside the start
        end); while a band has no free spot, queue in the next band further out."""
        half = self.corridor_length / 2
        for band in range(MAX_ENTRANCE_BANDS):
            near = half + band * self.entrance_depth
            s_range = sorted((-direction * near, -direction * (near + self.entrance_depth)))
            if self._place(human, axis, direction, s_range, robot, others,
                           robot_clearance=0.0, tries=ENTRANCE_TRIES_PER_BAND):
                return
        raise RuntimeError(
            f"no collision-free entrance spot within {MAX_ENTRANCE_BANDS} bands of "
            f"{self.entrance_depth} m behind the corridor end; the crowd is far too "
            "dense — lower sim.human_num or enlarge sim.corridor_width"
        )

    def _place(self, human, axis, direction, s_range, robot, others, robot_clearance,
               tries):
        """Try to put `human` at a collision-free spot with s in s_range, heading past
        the exit line of its flow. Returns whether a spot was found within `tries`."""
        robot_min_dist = max(
            robot_clearance, human.radius + robot.radius + self.discomfort_dist
        )
        for _ in range(tries):
            px, py = self._to_xy(
                axis, np.random.uniform(*s_range), self._sample_lateral(human.radius)
            )
            if norm((px - robot.px, py - robot.py)) < robot_min_dist:
                continue
            if any(
                norm((px - other.px, py - other.py))
                < human.radius + other.radius + self.discomfort_dist
                for other in others
            ):
                continue
            gx, gy = self._to_xy(
                axis,
                direction * (self.corridor_length / 2 + GOAL_OVERSHOOT),
                self._sample_lateral(human.radius),
            )
            human.set(px, py, gx, gy, 0, 0, 0)
            human.flow = (axis, direction)
            return True
        return False

    # --- extras ---------------------------------------------------------------

    @property
    def render_bounds(self):
        """(xmin, xmax, ymin, ymax): a square covering the corridor and its entrances."""
        half = self.corridor_length / 2 + max(GOAL_OVERSHOOT, self.entrance_depth)
        return (-half, half, -half, half)

    @property
    def walls(self):
        """The corridor walls as ((x0, y0), (x1, y1)) segments. They are physical: the
        env keeps pedestrians inside and ends the episode if the robot touches one.
        Where two corridors cross, the walls open up to form the junction."""
        # the walls run on past the corridor ends, far enough to enclose every entrance
        # band and the goal overshoot: there is no way around them
        end = self.corridor_length / 2 + max(
            GOAL_OVERSHOOT, MAX_ENTRANCE_BANDS * self.entrance_depth
        )
        half_w = self.corridor_width / 2
        # along-corridor spans covered by wall: everything, minus the junction
        spans = [(-end, end)] if len(self.axes) == 1 else [(-end, -half_w), (half_w, end)]
        return [
            (self._to_xy(axis, s0, t), self._to_xy(axis, s1, t))
            for axis in self.axes
            for t in (-half_w, half_w)
            for s0, s1 in spans
        ]
