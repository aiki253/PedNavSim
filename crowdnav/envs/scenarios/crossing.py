"""Crossing scenario: two corridors intersecting at a right angle (a "+" junction).

Pedestrians flow along the x corridor and along the y corridor, in both directions on
each (four flows: +x, -x, +y, -y), so the flows cross perpendicularly in the central
square. The robot travels straight through the junction along one of the two corridors
(random corridor and direction per episode).

Everything else (corridor geometry, steady-flow respawning through the entrances, robot
start/goal placement, determinism) is inherited from PassingScenario; see passing.py.
"""

from crowdnav.envs.scenarios.passing import PassingScenario


class CrossingScenario(PassingScenario):
    """Four pedestrian flows on two perpendicular corridors crossing at the origin."""

    axes = (0, 1)
