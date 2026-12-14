"""Dataset playback scenario: pedestrians replay recorded ETH/UCY trajectories.

Refer:
  - HiCrowd (Zhu et al., ICRA 2026): https://github.com/test-bai-cpu/HiCrowd
    Copyright (c) 2026 PL (MIT)
  - dataset-crowd-simulation (Allan Wang):
    https://github.com/allanwangliqian/dataset-crowd-simulation
    Copyright (c) 2025 Allan Wang (MIT)
  (see THIRD-PARTY-NOTICES.md at the repo root)

Humans do not react to the robot (HiCrowd's "offline" setting). The scenario owns the
crowd population: it spawns pedestrians when they appear in the recording, despawns
them when their track ends, and drives each human's PlaybackPolicy frame cursor.

The file has two halves:
  - trajectory loading, ported from HiCrowd's sim/data_loader.py (itself from Allan
    Wang's dataset-crowd-simulation). The parsing, per-person interpolation, fps
    resampling and frame-centric indexing are kept verbatim so playback matches those
    simulators. Deltas from the original:
      - no cv2: the UCY pixel->meter homography is solved with a small numpy DLT from
        the same 4 point correspondences (exact for 4 points, identical up to scale)
      - no video files: total_num_frames always comes from the last annotated frame
      - ATC / synthetic readers are not ported
  - the scenario itself. Episode cases are generated with the procedure of
    dataset-crowd-simulation's test_case_generation.py: a case is a (robot start/goal
    task, start frame) pair where the robot, driving straight at v_pref, would reach
    the middle of the scene's focus region at a moment when at least `min_people`
    pedestrians are inside it. The check regions and start/goal positions per scene
    are taken from that script. Case choice is driven by the global numpy RNG, which
    the env seeds per episode, so test cases are deterministic like the other
    scenarios.

Expected data layout (see data/datasets/, files from the OpenTraj collection,
fetched by scripts/download_eth_ucy.sh):
  ewap_dataset/seq_eth/obsmat.txt
  ewap_dataset/seq_hotel/obsmat.txt
  ucy_dataset/zara/data_zara/crowds_zara01.vsp            (+ zara02, zara03)
  ucy_dataset/university_students/data_university_students/students003.vsp (+ 001)
"""

import logging
from functools import cache

import numpy as np

log = logging.getLogger(__name__)

# ======================================================================
# trajectory loading (HiCrowd data_loader.py port)
# ======================================================================

# friendly scene name -> (dataset, flag) as used by the original loaders
SCENES = {
    "eth": ("eth", 0),
    "hotel": ("eth", 1),
    "zara1": ("ucy", 0),
    "zara2": ("ucy", 1),
    "univ": ("ucy", 2),
    "zara3": ("ucy", 3),
    "univ2": ("ucy", 4),
}


def _find_homography(src_pts, dst_pts):
    """Exact 4-point homography via DLT (replaces cv2.findHomography)."""
    A = []
    for (x, y), (u, v) in zip(src_pts, dst_pts, strict=True):
        A.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        A.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    _, _, vt = np.linalg.svd(np.array(A, dtype=np.float64))
    H = vt[-1].reshape(3, 3)
    return H / H[2, 2]


class TrajectoryData:
    """Per-person and per-frame pedestrian tracks of one scene, resampled to target_fps.

    people_start_frame[i] / people_end_frame[i]: first/last frame of person i
    people_coords[i]:   (T_i, 2) world positions, one row per frame
    people_vels[i]:     (T_i, 2) world velocities
    frame_positions[f] / frame_pedidx[f]: positions / person indices present in frame f
    """

    def __init__(self, dataset, flag, target_fps, base_path):
        self.dataset = dataset
        self.flag = flag

        self.frame_id_list = []
        self.person_id_list = []
        self.x_list = []
        self.y_list = []
        self.vx_list = []
        self.vy_list = []

        self.people_start_frame = []
        self.people_end_frame = []
        self.people_coords = []
        self.people_vels = []

        if dataset == "eth":
            in_fps = 15
            self._read_eth_data(base_path, flag)
        elif dataset == "ucy":
            in_fps = 25
            self._read_ucy_data(base_path, flag)
        else:
            raise ValueError(f"dataset must be 'eth' or 'ucy', got {dataset!r}")

        self._organize_frame()
        if in_fps != target_fps:
            self._frame_matching(in_fps, target_fps)
        self._index_frames()

    # --- raw file readers -------------------------------------------------

    def _read_eth_data(self, base_path, flag):
        folder = {0: "seq_eth", 1: "seq_hotel"}.get(flag)
        if folder is None:
            raise ValueError("flag for 'eth' should be 0 or 1")

        fname = f"{base_path}/ewap_dataset/{folder}/obsmat.txt"
        with open(fname) as f:
            for line in f:
                fields = line.split()
                if not fields:
                    continue
                frame_id, person_id, x, _z, y, vx, _vz, vy = fields
                self.frame_id_list.append(int(round(float(frame_id))))
                self.person_id_list.append(int(round(float(person_id))))
                self.x_list.append(float(x))
                self.y_list.append(float(y))
                self.vx_list.append(float(vx))
                self.vy_list.append(float(vy))
        log.info("ETH data reading done (%s)", folder)

    def _read_ucy_data(self, base_path, flag):
        try:
            folder, source = {
                0: ("zara", "crowds_zara01"),
                1: ("zara", "crowds_zara02"),
                2: ("university_students", "students003"),
                3: ("zara", "crowds_zara03"),
                4: ("university_students", "students001"),
            }[flag]
        except KeyError:
            raise ValueError("flag for 'ucy' should be 0 - 4") from None

        # approximate pixel->meter homography (same correspondences as the original)
        offx, offy = 17.5949, 9.665722
        pts_img = [(476, 117), (562, 117), (562, 311), (476, 311)]
        pts_wrd = [
            (0 + offx, 0 + offy),
            (1.81 + offx, 0 + offy),
            (1.81 + offx, 4.63 + offy),
            (0 + offx, 4.63 + offy),
        ]
        H = _find_homography(pts_img, pts_wrd)

        fname = f"{base_path}/ucy_dataset/{folder}/data_{folder}/{source}.vsp"
        with open(fname) as f:
            person_id = 0
            mem_x = mem_y = 0.0
            mem_frame_id = 0
            record_switch = True
            for idx, line in enumerate(f):
                fields = line.split()
                if len(fields) == 6:
                    person_id += 1
                    record_switch = False
                    # (idx > 0 in the original; the extra emptiness check tolerates the
                    # OpenTraj header line, which is 6 tokens like a spline header)
                    if idx > 0 and self.vx_list:
                        # repeat the previous person's last velocity for their final point
                        self.vx_list.append(self.vx_list[-1])
                        self.vy_list.append(self.vy_list[-1])
                if len(fields) in (8, 4):
                    x, y = float(fields[0]), float(fields[1])
                    frame_id = int(fields[2])
                    pt = H @ np.array([x, y, 1.0])
                    x, y = pt[0] / pt[2], pt[1] / pt[2]
                    self.x_list.append(x)
                    self.y_list.append(y)
                    self.frame_id_list.append(frame_id)
                    self.person_id_list.append(person_id)
                    if record_switch:
                        # velocities are not annotated: finite difference at 25 fps
                        vx = (x - mem_x) / (frame_id - mem_frame_id)
                        vy = (y - mem_y) / (frame_id - mem_frame_id)
                        self.vx_list.append(vx * 25)
                        self.vy_list.append(vy * 25)
                    else:
                        record_switch = True
                    mem_x, mem_y = x, y
                    mem_frame_id = frame_id
            self.vx_list.append(self.vx_list[-1])
            self.vy_list.append(self.vy_list[-1])
        log.info("UCY data reading done (%s)", source)

    # --- processing (verbatim ports) ---------------------------------------

    def _organize_frame(self):
        """Connect each person's annotated control points into a per-frame track,
        linearly interpolating the frames between annotations."""
        num_people = max(self.person_id_list)
        for i in range(num_people):
            got_start = False
            prev_frame = curr_frame = 0
            person_coords, person_velocity = [], []
            mem_x = mem_y = mem_vel_x = mem_vel_y = 0.0

            for j in range(len(self.frame_id_list)):
                if self.person_id_list[j] == (i + 1):
                    curr_frame = self.frame_id_list[j]
                    if not got_start:
                        got_start = True
                        self.people_start_frame.append(curr_frame)
                        person_coords.append((self.x_list[j], self.y_list[j]))
                        person_velocity.append((self.vx_list[j], self.vy_list[j]))
                    else:
                        num_interp = curr_frame - prev_frame
                        for k in range(num_interp):
                            ratio = float(k + 1) / float(num_interp)
                            person_coords.append(
                                (mem_x + ratio * (self.x_list[j] - mem_x),
                                 mem_y + ratio * (self.y_list[j] - mem_y))
                            )
                            person_velocity.append(
                                (mem_vel_x + ratio * (self.vx_list[j] - mem_vel_x),
                                 mem_vel_y + ratio * (self.vy_list[j] - mem_vel_y))
                            )
                    mem_x, mem_y = self.x_list[j], self.y_list[j]
                    mem_vel_x, mem_vel_y = self.vx_list[j], self.vy_list[j]
                    prev_frame = curr_frame

            if got_start:
                self.people_end_frame.append(curr_frame)
                self.people_coords.append(person_coords)
                self.people_vels.append(person_velocity)

        self.total_num_frames = max(self.people_end_frame)

    def _frame_matching(self, in_fps, out_fps):
        """Resample every person's track from in_fps to out_fps (bilinear in time)."""
        for i in range(len(self.people_start_frame)):
            curr_start = self.people_start_frame[i]
            curr_end = self.people_end_frame[i]
            # make sure the pedestrian exists in its new start frame and end frame
            new_start = int(np.ceil(curr_start / in_fps * out_fps))
            new_end = int(np.floor(curr_end / in_fps * out_fps))
            new_pos_array, new_vel_array = [], []
            for j in range(new_start, new_end + 1):
                old_frame_idx = j / out_fps * in_fps
                if abs(round(old_frame_idx) - old_frame_idx) < 1e-10:
                    idx = int(round(old_frame_idx)) - curr_start
                    new_pos_array.append(self.people_coords[i][idx])
                    new_vel_array.append(self.people_vels[i][idx])
                else:
                    prev_idx = int(np.floor(old_frame_idx)) - curr_start
                    next_idx = int(np.ceil(old_frame_idx)) - curr_start
                    ratio = (old_frame_idx - curr_start) - prev_idx
                    new_pos = (np.array(self.people_coords[i][prev_idx]) * (1 - ratio)
                               + np.array(self.people_coords[i][next_idx]) * ratio)
                    new_vel = (np.array(self.people_vels[i][prev_idx]) * (1 - ratio)
                               + np.array(self.people_vels[i][next_idx]) * ratio)
                    new_pos_array.append((new_pos[0], new_pos[1]))
                    new_vel_array.append((new_vel[0], new_vel[1]))
            self.people_start_frame[i] = new_start
            self.people_end_frame[i] = new_end
            self.people_coords[i] = new_pos_array
            self.people_vels[i] = new_vel_array

        self.total_num_frames = max(self.people_end_frame)

    def _index_frames(self):
        """Build the frame-centric index (original _data_processing) and freeze tracks
        into arrays. frame_positions[f] lists everyone present at frame f (1-based)."""
        self.people_coords = [np.asarray(c, dtype=np.float64) for c in self.people_coords]
        self.people_vels = [np.asarray(v, dtype=np.float64) for v in self.people_vels]

        self.frame_positions = [[]]
        self.frame_pedidx = [[]]
        for i in range(self.total_num_frames):
            curr_frame = i + 1
            positions, pedidx = [], []
            for j in range(len(self.people_start_frame)):
                if self.people_start_frame[j] <= curr_frame <= self.people_end_frame[j]:
                    positions.append(self.people_coords[j][curr_frame - self.people_start_frame[j]])
                    pedidx.append(j)
            self.frame_positions.append(positions)
            self.frame_pedidx.append(pedidx)

    # --- accessors used by the scenario ------------------------------------

    def peds_present(self, frame):
        """Person indices present at an absolute frame."""
        if frame < 1 or frame > self.total_num_frames:
            return []
        return list(self.frame_pedidx[frame])

    def track(self, ped_idx):
        """(start_frame, positions (T,2), velocities (T,2)) of one person."""
        return (self.people_start_frame[ped_idx],
                self.people_coords[ped_idx],
                self.people_vels[ped_idx])


@cache
def load_scene(scene, target_fps, base_path):
    """Load (and cache) one scene by its friendly name ('eth', 'hotel', 'zara1', ...)."""
    if scene not in SCENES:
        raise ValueError(f"unknown scene {scene!r}, expected one of {sorted(SCENES)}")
    dataset, flag = SCENES[scene]
    return TrajectoryData(dataset, flag, target_fps, base_path)


# ======================================================================
# the scenario
# ======================================================================

# per-scene case-generation parameters from dataset-crowd-simulation
# check_region: [[xmin, ymin], [xmax, ymax]] focus region that must contain pedestrians
# tasks: robot (start, goal) pairs; first two cross the flow, last two follow it
SCENE_CASES = {
    "eth": {
        "check_region": [[2, 2], [8, 8]],
        "tasks": [([-8, 5], [15, 5]), ([15, 5], [-8, 5]),
                  ([5, 0], [5, 12.5]), ([5, 12.5], [5, 0])],
    },
    "hotel": {
        "check_region": [[-1, -6], [5, 0]],
        "tasks": [([2, -10.5], [2, 4.5]), ([2, 4.5], [2, -10.5]),
                  ([5, -3], [-3, -3]), ([-3, -3], [5, -3])],
    },
    "zara1": {
        "check_region": [[4.5, 2], [10.5, 8]],
        "tasks": [([-0.5, 5], [15.5, 5]), ([15.5, 5], [-0.5, 5]),
                  ([7.5, 8], [7.5, 2]), ([7.5, 2], [7.5, 8])],
    },
    "zara2": {
        "check_region": [[4.5, 3], [10.5, 9]],
        "tasks": [([-0.5, 6], [16, 6]), ([16, 6], [-0.5, 6]),
                  ([7.5, 9], [7.5, 2.5]), ([7.5, 2.5], [7.5, 9])],
    },
    "univ": {
        "check_region": [[4.5, 3], [10.5, 9]],
        "tasks": [([0, 6], [16, 6]), ([16, 6], [0, 6]),
                  ([7.5, 13], [7.5, 0]), ([7.5, 0], [7.5, 13])],
    },
}

# no pedestrian may spawn within this distance of the robot's start (original value)
CHECK_START_RADIUS = 1.0


class DatasetPlaybackScenario:
    """Replays ETH/UCY recordings; owns spawning/despawning of the pedestrians."""

    # tells the env that this scenario manages the human population itself
    manages_population = True

    # per-scene case table and scene loader; replay subclasses for other datasets
    # (e.g. dense_playback) override these two and inherit everything else
    scene_cases = SCENE_CASES
    _load_scene = staticmethod(load_scene)

    def __init__(self, dset_path, scenes, time_step, min_people=5, interval_factor=3):
        self.time_step = time_step
        self.fps = 1.0 / time_step
        self.min_people = min_people
        self.interval_factor = interval_factor
        self.scenes = {name: self._load_scene(name, self.fps, dset_path) for name in scenes}

        self._cases = None  # built lazily: needs the robot's v_pref

        # per-episode state
        self.data = None
        self.case = None
        self.frame = 0
        self._free_ids = []
        self._skipped_peds = 0

    @classmethod
    def build(cls, config):
        dset = config.sim.dataset
        if config.pedestrian.name != "playback":
            raise ValueError(
                f"the {config.sim.scenario} scenario needs playback pedestrians; "
                "run with pedestrian=playback"
            )
        return cls(
            dset_path=dset.path,
            scenes=list(dset.scenes),
            time_step=config.sim.time_step,
            min_people=dset.min_people,
            interval_factor=dset.interval_factor,
        )

    # --- case generation (ported from test_case_generation.py) -------------

    def _build_cases(self, robot_speed):
        interval = int(self.interval_factor * self.fps)
        cases = []
        for scene, data in self.scenes.items():
            params = self.scene_cases[scene]
            (xmin, ymin), (xmax, ymax) = params["check_region"]
            mid = np.array([(xmin + xmax) / 2, (ymin + ymax) / 2])

            valid_frames = []
            for f in range(0, data.total_num_frames + 1, interval):
                in_box = sum(
                    1 for x, y in data.frame_positions[f]
                    if xmin < x < xmax and ymin < y < ymax
                )
                if in_box >= self.min_people:
                    valid_frames.append(f)

            for start, goal in params["tasks"]:
                start = np.array(start, dtype=float)
                time_to_mid = int(round(np.linalg.norm(mid - start) / robot_speed * self.fps))
                for v_frame in valid_frames:
                    if v_frame < time_to_mid:
                        continue
                    start_frame = v_frame - time_to_mid
                    ped_near_start = any(
                        np.linalg.norm(start - pos) < CHECK_START_RADIUS
                        for pos in data.frame_positions[start_frame]
                    )
                    if not ped_near_start:
                        cases.append({
                            "scene": scene,
                            "start": start,
                            "goal": np.array(goal, dtype=float),
                            "start_frame": start_frame,
                        })
        if not cases:
            raise RuntimeError(
                "no dataset playback cases found; lower sim.dataset.min_people "
                "or check sim.dataset.scenes"
            )
        counts = {s: sum(1 for c in cases if c["scene"] == s) for s in self.scenes}
        log.info(f"dataset playback: {len(cases)} cases ({counts})")
        return cases

    # --- env hooks ----------------------------------------------------------

    def spawn_robot(self, robot):
        if self._cases is None:
            self._cases = self._build_cases(robot.v_pref)
        self.case = self._cases[np.random.randint(len(self._cases))]
        self.data = self.scenes[self.case["scene"]]
        self.frame = self.case["start_frame"]

        (px, py), (gx, gy) = self.case["start"], self.case["goal"]
        theta = np.arctan2(gy - py, gx - px)  # face the goal, like HiCrowd
        robot.set(px, py, gx, gy, 0, 0, theta)

    def spawn_initial_humans(self, env):
        """Create the humans present at the case's start frame. Called by env.reset."""
        self._free_ids = list(range(env.max_human_num))
        self._skipped_peds = 0
        humans = []
        for ped_idx in self.data.peds_present(self.frame):
            human = self._spawn_ped(env, ped_idx)
            if human is not None:
                humans.append(human)
        return humans

    def sync_population(self, env):
        """Advance one frame: drop pedestrians whose track ended, add the ones that
        appear, and sync every playback cursor. Called by env.step after the world
        has advanced; the env regenerates visibility and observations afterwards."""
        self.frame += 1

        keep = []
        for k, human in enumerate(env.humans):
            human.policy.set_frame(self.frame)
            if human.policy.cursor < len(human.policy.positions):
                keep.append(k)
            else:
                self._free_ids.append(human.id)
        if len(keep) < len(env.humans):
            env.humans = [env.humans[k] for k in keep]
            env.last_human_states = env.last_human_states[keep]

        active = {human.ped_idx for human in env.humans}
        for ped_idx in self.data.peds_present(self.frame):
            if ped_idx in active:
                continue
            human = self._spawn_ped(env, ped_idx)
            if human is not None:
                env.humans.append(human)
                # unseen yet: dummy far-away belief row, like the random add path
                env.last_human_states = np.concatenate(
                    (env.last_human_states, np.array([[15.0, 15.0, 0.0, 0.0, 0.3]])), axis=0
                )

        env.human_num = len(env.humans)

    def _spawn_ped(self, env, ped_idx):
        """Create one human replaying track ped_idx, or None if all id slots are taken
        (it is retried every frame until a slot frees up)."""
        if not self._free_ids:
            self._skipped_peds += 1
            if self._skipped_peds == 1:
                log.warning(
                    f"more concurrent pedestrians than sim.human_num "
                    f"({env.max_human_num}) in scene {self.case['scene']}; "
                    f"extra pedestrians are delayed until a slot frees up"
                )
            return None
        start_frame, positions, velocities = self.data.track(ped_idx)
        human = env._make_human()
        human.policy.set_track(positions, start_frame, self.frame)
        i = self.frame - start_frame
        human.set(
            positions[i][0], positions[i][1],
            positions[-1][0], positions[-1][1],  # goal: where the recording ends
            velocities[i][0], velocities[i][1], 0,
        )
        self._free_ids.sort()
        human.id = self._free_ids.pop(0)
        human.ped_idx = ped_idx
        return human

    # --- extras ---------------------------------------------------------------

    @property
    def render_bounds(self):
        """(xmin, xmax, ymin, ymax) covering all configured scenes' tracks and tasks."""
        xs, ys = [], []
        for scene, data in self.scenes.items():
            for coords in data.people_coords:
                if len(coords):
                    xs.extend((coords[:, 0].min(), coords[:, 0].max()))
                    ys.extend((coords[:, 1].min(), coords[:, 1].max()))
            for start, goal in self.scene_cases[scene]["tasks"]:
                xs.extend((start[0], goal[0]))
                ys.extend((start[1], goal[1]))
        margin = 1.0
        return (min(xs) - margin, max(xs) + margin, min(ys) - margin, max(ys) + margin)
