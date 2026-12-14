from typing import NamedTuple

import numpy as np


class FullState(NamedTuple):
    """Full state of an agent, known only to the agent itself."""

    px: float
    py: float
    vx: float
    vy: float
    radius: float
    gx: float
    gy: float
    v_pref: float
    theta: float


class ObservableState(NamedTuple):
    """The part of an agent's state that other agents can observe."""

    px: float
    py: float
    vx: float
    vy: float
    radius: float


class JointState:
    """The ego agent's full state plus the observable states of all other agents."""

    def __init__(self, self_state, human_states):
        # self_state: FullState or list of length 9
        # human_states: list of ObservableState, nested list [n, 5], or flat list of length n*5
        self.self_state = FullState(*self_state)

        states = []
        if len(np.shape(human_states)) == 2:
            for human_state in human_states:
                states.append(ObservableState(*human_state))
        else:
            assert len(human_states) % 5 == 0
            for i in range(len(human_states) // 5):
                states.append(ObservableState(*human_states[i * 5 : (i + 1) * 5]))
        self.human_states = states

    def to_flat_list(self):
        """Flatten to a list of length 9 + 5 * human_num."""
        flat = list(self.self_state)
        for human_state in self.human_states:
            flat.extend(human_state)
        return flat
