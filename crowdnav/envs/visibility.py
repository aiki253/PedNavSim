import numpy as np


def detect_visible(state1, state2, fov, sensor_range=None, holonomic_heading=True):
    """Return True if agent2 (state2) is inside agent1's (state1) field of view and sensor range.

    state1/state2: anything with px, py, vx, vy, radius (state2) / theta (state1).
    fov: agent1's field of view in radians.
    sensor_range: if None, only the FOV is checked.
    holonomic_heading: derive agent1's heading from velocity (holonomic) or theta (unicycle).
    """
    if holonomic_heading:
        real_theta = np.arctan2(state1.vy, state1.vx)
    else:
        real_theta = state1.theta

    v_fov = np.array([np.cos(real_theta), np.sin(real_theta)])
    v_12 = np.array([state2.px - state1.px, state2.py - state1.py])
    v_fov = v_fov / np.linalg.norm(v_fov)
    v_12 = v_12 / np.linalg.norm(v_12)
    offset = np.arccos(np.clip(np.dot(v_fov, v_12), a_min=-1, a_max=1))

    in_fov = np.abs(offset) <= fov / 2

    if sensor_range is None:
        return bool(in_fov)

    dist = np.linalg.norm([state1.px - state2.px, state1.py - state2.py]) - state1.radius - state2.radius
    return bool(in_fov and dist <= sensor_range)
