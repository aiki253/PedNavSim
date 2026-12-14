"""Static wall geometry shared by the simulator, the pedestrian policies and rendering.

Walls are line segments stored as a float array of shape (num_walls, 4): x0, y0, x1, y1.
A scenario that has walls exposes them as its `walls` attribute; scenarios without the
attribute have none.
"""

import numpy as np


def as_wall_array(walls):
    """Normalize a sequence of ((x0, y0), (x1, y1)) segments or an (n, 4) array to a
    float (n, 4) array; no walls -> shape (0, 4)."""
    array = np.asarray(walls, dtype=np.float64).reshape(-1, 4)
    if np.any(np.all(array[:, :2] == array[:, 2:], axis=1)):
        raise ValueError("a wall segment has zero length")
    return array


def closest_points(walls, px, py):
    """Closest point on every wall segment to (px, py): array of shape (num_walls, 2)."""
    start = walls[:, :2]
    seg = walls[:, 2:] - start
    rel = np.array([px, py]) - start
    frac = np.clip(np.sum(rel * seg, axis=1) / np.sum(seg * seg, axis=1), 0.0, 1.0)
    return start + frac[:, None] * seg


def distance_to_walls(walls, px, py):
    """Distance from (px, py) to the nearest wall (inf without walls)."""
    if len(walls) == 0:
        return float("inf")
    return float(np.min(np.linalg.norm(closest_points(walls, px, py) - (px, py), axis=1)))


def _crosses(wall, p0, p1):
    """True if the open path p0 -> p1 properly crosses the wall segment."""
    a, b = wall[:2], wall[2:]

    def side(u, v, w):
        return (v[0] - u[0]) * (w[1] - u[1]) - (v[1] - u[1]) * (w[0] - u[0])

    return side(a, b, p0) * side(a, b, p1) < 0 and side(p0, p1, a) * side(p0, p1, b) < 0


def path_crosses_wall(walls, p0, p1):
    """True if moving in a straight line from p0 to p1 passes through any wall."""
    return any(_crosses(wall, p0, p1) for wall in walls)


def resolve_wall_contact(walls, p0, p1, radius):
    """Physical wall constraint for a disc of `radius` that moved from p0 to p1.

    Returns the corrected end position: the disc never passes through a wall and never
    overlaps one (it is pushed back to exactly touching, which lets it slide along the
    wall). p0 must be a valid position (not overlapping a wall)."""
    p0 = np.asarray(p0, dtype=np.float64)
    p1 = np.asarray(p1, dtype=np.float64)
    # two passes: fixing one wall of a corner may push the disc into the other
    for _ in range(2):
        moved = False
        for wall in walls:
            if _crosses(wall, p0, p1):
                # put the disc back on p0's side, touching the wall
                a = wall[:2]
                direction = (wall[2:] - a) / np.linalg.norm(wall[2:] - a)
                normal = np.array([-direction[1], direction[0]])
                if np.dot(p0 - a, normal) < 0:
                    normal = -normal
                foot = a + np.dot(p1 - a, direction) * direction
                p1 = foot + normal * radius
                moved = True
                continue
            closest = closest_points(wall[None], p1[0], p1[1])[0]
            gap = np.linalg.norm(p1 - closest)
            if gap < radius:
                if gap == 0:
                    raise RuntimeError(
                        f"agent center lies exactly on a wall at {tuple(p1)}; "
                        "cannot resolve the contact direction"
                    )
                p1 = closest + (p1 - closest) / gap * radius
                moved = True
        if not moved:
            break
    return float(p1[0]), float(p1[1])
