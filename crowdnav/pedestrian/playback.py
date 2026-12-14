import numpy as np

from crowdnav.envs.core.actions import ActionXY
from crowdnav.pedestrian.base import PedestrianPolicy


class PlaybackPolicy(PedestrianPolicy):
    """Replays a recorded pedestrian trajectory (dataset playback, offline setting).

    The dataset-playback scenario attaches one track per human via set_track() and
    advances the shared frame cursor via set_frame() every env step. predict() returns
    the velocity that lands the human exactly on the next recorded position, so
    integration in Agent.step() cannot drift from the recording. Other agents
    (including the robot) are ignored by design: these humans do not react.
    """

    def __init__(self, time_step):
        super().__init__(time_step)
        self.positions = None  # (T, 2) recorded positions at env fps
        self.start_frame = 0  # absolute dataset frame of positions[0]
        self.cursor = 0  # index into positions for the current env step

    def set_track(self, positions, start_frame, frame):
        self.positions = np.asarray(positions)
        self.start_frame = start_frame
        self.set_frame(frame)

    def set_frame(self, frame):
        """Sync the cursor to an absolute dataset frame (called by the scenario)."""
        self.cursor = frame - self.start_frame

    @property
    def finished(self):
        """True once the recording has no next position to move to."""
        return self.cursor + 1 >= len(self.positions)

    def predict(self, state) -> ActionXY:
        return ActionXY(*self._velocity_towards(
            (state.self_state.px, state.self_state.py), self.cursor + 1
        ))

    def predict_future(self, pos, offset):
        """Velocity from pos towards the recorded position `offset + 1` steps ahead of
        the current frame. Used by the env's ground-truth future-trajectory rollout."""
        return self._velocity_towards(pos, self.cursor + offset + 1)

    def _velocity_towards(self, pos, index):
        index = min(index, len(self.positions) - 1)
        if index <= self.cursor and index == len(self.positions) - 1:
            return 0.0, 0.0  # recording exhausted: stand still until despawned
        target = self.positions[index]
        return ((target[0] - pos[0]) / self.time_step,
                (target[1] - pos[1]) / self.time_step)
