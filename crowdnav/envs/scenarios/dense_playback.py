"""Dense-crowd playback: pedestrians replay the MADRAS Festival-of-Lights recordings.

Data: Dufour et al., "Dense Crowd Dynamics and Pedestrian Trajectories: A Multiscale
Field Dataset from the Festival of Lights in Lyon", Scientific Data 12, 718 (2025),
https://doi.org/10.1038/s41597-025-04732-3. Files from Zenodo
(https://doi.org/10.5281/zenodo.13830435, CC-BY 4.0), fetched by
scripts/download_madras.sh.

Only the TopView sequences are replayed: a zenith camera over a ~9.5 x 5.2 m section
of Place des Terreaux (Lyon) at 30 fps, tracks already in local meter coordinates,
with local densities up to ~4 ped/m^2 — far denser than ETH/UCY (peak 30-122
concurrent pedestrians per sequence vs eth's 26 at 4 fps). The LargeView sequences
are deliberately not supported: up to ~600 concurrent pedestrians (unusable
observation sizes) and tracks with frame gaps.

The scenario reuses DatasetPlaybackScenario wholesale (population management, case
generation, playback cursors) — only the trajectory loader and the per-scene case
table differ. All nine sequences share one camera site and one local frame, so they
share one case geometry. The dominant pedestrian flow is westward (-x) in every
sequence; tasks 1-2 cross that flow (south<->north), task 3 goes with it, task 4
against it. Mean walking speed in the recordings is 0.6-1.1 m/s.

Expected data layout (see scripts/download_madras.sh):
  madras_dataset/TopView_trajectories/TopView_1A.txt   (+ 1B, 1C, 2A..2F)
"""

import logging
from functools import cache
from pathlib import Path

import numpy as np

from crowdnav.envs.scenarios.dataset_playback import (
    DatasetPlaybackScenario,
    TrajectoryData,
)

log = logging.getLogger(__name__)

# friendly scene name -> TopView file stem
SCENES = {
    "topview_1a": "TopView_1A",
    "topview_1b": "TopView_1B",
    "topview_1c": "TopView_1C",
    "topview_2a": "TopView_2A",
    "topview_2b": "TopView_2B",
    "topview_2c": "TopView_2C",
    "topview_2d": "TopView_2D",
    "topview_2e": "TopView_2E",
    "topview_2f": "TopView_2F",
}

IN_FPS = 30  # TopView recording rate (stated in every file header)


class MadrasTrajectoryData(TrajectoryData):
    """Per-person and per-frame tracks of one MADRAS TopView sequence.

    Fills the TrajectoryData track lists directly (vectorized — the files are
    per-frame dense, ~500k rows, so the control-point interpolation pass of the
    parent class is both unnecessary and far too slow), then reuses the parent's
    fps resampling and frame indexing verbatim.
    """

    def __init__(self, sequence, target_fps, base_path):
        self.dataset = "madras"
        self.flag = sequence

        self.people_start_frame = []
        self.people_end_frame = []
        self.people_coords = []
        self.people_vels = []

        self._read_madras_data(base_path, sequence)

        self.total_num_frames = max(self.people_end_frame)
        if IN_FPS != target_fps:
            self._frame_matching(IN_FPS, target_fps)
        self._index_frames()

    def _read_madras_data(self, base_path, sequence):
        fname = f"{base_path}/madras_dataset/TopView_trajectories/{sequence}.txt"
        if not Path(fname).is_file():
            raise FileNotFoundError(
                f"{fname} not found; fetch the MADRAS data with scripts/download_madras.sh"
            )

        # columns: id frame x/m y/m z/m id_global t/s x_RGF y_RGF (see file header)
        raw = np.loadtxt(fname, comments="#")
        if raw.ndim != 2 or raw.shape[1] != 9:
            raise ValueError(
                f"{fname}: expected 9 whitespace-separated columns "
                f"(id frame x y z id_global t x_RGF y_RGF), got shape {raw.shape}"
            )

        ids = raw[:, 0].astype(np.int64)
        frames = raw[:, 1].astype(np.int64) + 1  # file frames are 0-based; index is 1-based
        order = np.lexsort((frames, ids))
        ids, frames, coords = ids[order], frames[order], raw[order, 2:4]

        for pid in np.unique(ids):
            sel = ids == pid
            fr, pos = frames[sel], coords[sel]
            gaps = np.diff(fr)
            if len(fr) > 1 and not np.all(gaps == 1):
                raise ValueError(
                    f"{fname}: person {pid} has non-contiguous frames "
                    f"(diffs {sorted(set(gaps.tolist()))}); the loader assumes "
                    "gap-free per-frame TopView tracks"
                )
            # velocities are not annotated: forward difference at the recording rate,
            # repeating the last value for the final frame (UCY-loader convention)
            vel = np.zeros_like(pos)
            if len(pos) > 1:
                vel[:-1] = (pos[1:] - pos[:-1]) * IN_FPS
                vel[-1] = vel[-2]
            self.people_start_frame.append(int(fr[0]))
            self.people_end_frame.append(int(fr[-1]))
            self.people_coords.append(pos)
            self.people_vels.append(vel)

        log.info("MADRAS data reading done (%s)", sequence)


@cache
def load_scene(scene, target_fps, base_path):
    """Load (and cache) one TopView sequence by its friendly name ('topview_1a', ...)."""
    if scene not in SCENES:
        raise ValueError(f"unknown scene {scene!r}, expected one of {sorted(SCENES)}")
    return MadrasTrajectoryData(SCENES[scene], target_fps, base_path)


# One case geometry for all sequences (same camera site, same local frame).
# check_region: the densest central part of the camera footprint; every sequence's
# tracks cover x in [-5.5, 3.0], y in [1.0, 5.5], and the dominant flow is westward.
# tasks: robot (start, goal) pairs — starts/goals sit just outside the tracked area.
_CASE = {
    "check_region": [[-4.0, 1.5], [1.5, 5.0]],
    "tasks": [
        ([-1.25, -1.0], [-1.25, 7.5]),  # cross the flow, south -> north
        ([-1.25, 7.5], [-1.25, -1.0]),  # cross the flow, north -> south
        ([4.5, 3.25], [-7.0, 3.25]),    # with the (westward) flow
        ([-7.0, 3.25], [4.5, 3.25]),    # against the flow
    ],
}

DENSE_SCENE_CASES = {scene: _CASE for scene in SCENES}


class DensePlaybackScenario(DatasetPlaybackScenario):
    """Replays MADRAS TopView recordings; population logic inherited unchanged."""

    scene_cases = DENSE_SCENE_CASES
    _load_scene = staticmethod(load_scene)
