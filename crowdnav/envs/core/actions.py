from typing import NamedTuple


class ActionXY(NamedTuple):
    """Holonomic action: velocity command in world frame."""

    vx: float
    vy: float


class ActionRot(NamedTuple):
    """Unicycle action: forward velocity and rotation (delta theta) over one time step."""

    v: float
    r: float
