# CrowdNav-Base

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.4%2B-EE4C2C?logo=pytorch&logoColor=white)
![Gymnasium](https://img.shields.io/badge/Gymnasium-1.0%2B-0081A5)
![Hydra](https://img.shields.io/badge/Config-Hydra%201.3-89b8cd)
![uv](https://img.shields.io/badge/Package%20Manager-uv-DE5FE9?logo=uv&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

Research base for **robot navigation in pedestrian crowds**. One simulator, one
policy interface, one evaluation loop — so RL, MPC, and reactive planners can be
compared side by side just by swapping a config group. (It is a modernized rebuild of
[CrowdNav_Prediction_AttnGraph](https://github.com/Shuijing725/CrowdNav_Prediction_AttnGraph)
— Python 3.11+, PyTorch 2.x, Gymnasium, Hydra — and weights trained with the original
repo remain loadable.)

- **6 robot policies**: ORCA, Social Force, MPPI, GST-MPPI, SARL, CrowdNav++ (attn_gst_rl)
- **3 pedestrian models**: ORCA, Social Force, dataset playback
- **5 environments**: randomized circle crossing, corridor passing, perpendicular crossing, ETH/UCY real-data replay, MADRAS dense-crowd replay
- Deterministic test cases, parallel evaluation, wandb training metrics

## Setup

Requires [uv](https://docs.astral.sh/uv/) and gcc/g++.

<details>
<summary>Installing uv (if you don't have it)</summary>

- macOS / Linux:

  ```bash
  curl -LsSf https://astral.sh/uv/install.sh | sh
  ```

- Windows (WSL with the command above is recommended; native PowerShell also works):

  ```powershell
  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
  ```
</details>

<details>
<summary>Installing gcc/g++/make (if you don't have it)</summary>

- macOS:
  the Xcode Command Line Tools are usually already installed; if not:
  ```bash
  xcode-select --install
  ```

- Ubuntu / Debian / WSL:

  ```bash
  sudo apt update && sudo apt install build-essential
  ```
</details>

One command installs all dependencies from `uv.lock`, and builds [Python-RVO2](https://github.com/sybrenstuvel/Python-RVO2) (the ORCA backend) from source.

```bash
uv sync
```

Pretrained weights are not stored in git. Fetch the GST trajectory predictor (needed by
`robot=gst_mppi` and `robot=attn_gst_rl`) and the CrowdNav++ policy checkpoint (into
`models/`, ~12 MB, checksum-verified, from the
[original repository](https://github.com/Shuijing725/CrowdNav_Prediction_AttnGraph)):

```bash
./scripts/download_models.sh
```

Optional — only needed for the [ETH/UCY dataset playback](#dataset-playback-eth--ucy)
and [MADRAS dense playback](#dense-playback-madras--festival-of-lights-lyon)
environments (into `data/datasets/`):

```bash
./scripts/download_datasets.sh   # everything (~37 MB); or individually:
./scripts/download_eth_ucy.sh    #   ETH/UCY, ~3 MB, mirrored by OpenTraj
./scripts/download_madras.sh     #   MADRAS,  ~34 MB, from Zenodo
```

## Quick start

```bash
# evaluate a baseline: 500 deterministic episodes, metrics printed + saved
uv run python -m crowdnav.evaluate robot=orca

# watch one episode live
uv run python -m crowdnav.evaluate robot=mppi eval.visualize=true eval.episodes=1

# train an RL policy (metrics stream to wandb)
uv run python -m crowdnav.train robot=attn_gst_rl robot.checkpoint=null
```

Every run writes to `outputs/<timestamp>_<job>/` (checkpoints, logs, `metrics.json`,
and the resolved config) and is reproducible from its saved `.hydra/config.yaml`.

## Environments

Five episode layouts (`sim.scenario`), all mapping episode indices to deterministic
per-case seeds, so results are comparable across methods and runs.

<div align="center">

| Circle crossing (`sim=default`) | Dataset playback (`sim=dataset_playback`) | Dense playback (`sim=dense_playback`) |
|:---:|:---:|:---:|
| <img src="docs/videos/env/circle_crossing.gif" width="320"/> | <img src="docs/videos/env/dataset_playback.gif" width="320"/> | <img src="docs/videos/env/dense_playback.gif" width="320"/> |

| Passing (`sim=passing`) | Crossing (`sim=crossing`) |
|:---:|:---:|
| <img src="docs/videos/env/passing.gif" width="320"/> | <img src="docs/videos/env/crossing.gif" width="320"/> |

</div>

*All comparison videos in this README are deterministic single episodes
(`seed=425`, default sim config) played at 2× real time.*

### Circle crossing (default)

<details>
<summary>Description & example commands</summary>

Pedestrians spawn on a circle and cross to the opposite side; the robot must cut
through the crowd to its goal. Crowd size, attribute randomization, and robot
visibility are all overridable:

```bash
uv run python -m crowdnav.evaluate robot=orca                        # default: 20 pedestrians
uv run python -m crowdnav.evaluate robot=orca sim.human_num=10 sim.human_num_range=3   # 7–13 per episode
uv run python -m crowdnav.evaluate robot=orca robot.body.visible=true  # crowd reacts to the robot
uv run python -m crowdnav.evaluate robot=orca sim.humans.v_pref=1.5 sim.humans.radius=0.4
uv run python -m crowdnav.evaluate robot=orca sim.randomize_attributes=false
```

By default the robot is *invisible* to the crowd (the standard hardest setting);
`robot.body.visible=true` makes pedestrians react to it.

</details>

### Passing / Crossing (corridor flows)

<details>
<summary>Description & example commands</summary>

Two synthetic steady-flow layouts:

- **Passing** (`sim=passing`): one long horizontal corridor with pedestrians walking in
  both directions (+x and −x) and passing each other; the robot travels along the corridor.
- **Crossing** (`sim=crossing`): two perpendicular corridors forming a "+" junction with
  four flows (+x, −x, +y, −y) crossing in the middle; the robot goes straight through the
  junction along one of the corridors.

At reset the crowd is spread along the corridor(s). A pedestrian that walks out through
its exit line is replaced by a new one entering at its flow's start end, so the
population (`sim.human_num`) and the flows stay constant.

The corridors have **physical walls** (gray lines). Pedestrians avoid them (ORCA: static
obstacles; social force: a repulsive wall force) and the simulator never lets one pass
through. A robot that touches a wall ends the episode as a collision (logged as
`WallCollision`, counted in the collision rate). The static wall map is part of the
`state` observation (`obs["walls"]`, one `x0, y0, x1, y1` row per segment), which
`orca`, `social_force`, `mppi` and `gst_mppi` use to avoid walls. The graph observations
of the RL policies (`attn_gst_rl`) carry no wall information and `sarl` ignores it, so
those policies are wall-blind here until they are extended and retrained. Walls do not
block sight (agents see each other around the junction corners).
Robot start/goal lie `sim.robot_travel` apart, inside the corridor, with a random
direction (and corridor) per episode.

```bash
uv run python -m crowdnav.evaluate sim=passing robot=orca
uv run python -m crowdnav.evaluate sim=crossing robot=mppi eval.episodes=100
uv run python -m crowdnav.evaluate sim=passing robot=orca sim.human_num=30 sim.corridor_width=10
uv run python -m crowdnav.evaluate sim=crossing robot=orca pedestrian=social_force \
    eval.visualize=true eval.episodes=1
```

</details>

### Dataset playback (ETH / UCY)

<details>
<summary>Description & example commands</summary>

Replays real pedestrian recordings instead of simulating a reactive crowd: humans
follow their recorded ETH/UCY trajectories exactly, appear and disappear when they do
in the recording, and ignore the robot (the "offline" setting of HiCrowd /
dataset-crowd-simulation, whose data pipeline and test-case generation this ports).
Episode cases pair a robot start/goal task (crossing or following the crowd flow) with
a start frame where the scene is busy.

```bash
./scripts/download_eth_ucy.sh   # once; ~3 MB of annotations, mirrored by OpenTraj

uv run python -m crowdnav.evaluate sim=dataset_playback pedestrian=playback robot=orca
uv run python -m crowdnav.evaluate sim=dataset_playback pedestrian=playback robot=mppi \
    "sim.dataset.scenes=[eth,hotel,zara1,zara2,univ]" eval.episodes=100
uv run python -m crowdnav.evaluate sim=dataset_playback pedestrian=playback robot=orca \
    eval.visualize=true eval.episodes=1
```

Scenes: `eth`, `hotel`, `zara1`, `zara2`, `univ` (plus `zara3`, `univ2` for playback
only — no case definitions). `sim.human_num` bounds concurrent pedestrians (the
observation array size); raise it (e.g. to 51 for `univ`) to replay dense scenes
faithfully.

</details>

### Dense playback (MADRAS — Festival of Lights, Lyon)

<details>
<summary>Description & example commands</summary>

Same replay mechanics as dataset playback, but on the MADRAS dense-crowd recordings
(Dufour et al., [Scientific Data 2025](https://doi.org/10.1038/s41597-025-04732-3),
CC-BY 4.0): a zenith camera over a ~9.5 × 5.2 m section of Place des Terreaux during
the 2022 Festival of Lights, at local densities up to ~4 ped/m² — 30–122 concurrent
pedestrians vs ETH's 26. Robot tasks cross the dominant (westward) crowd flow, follow
it, or push against it. Reactive baselines fail most episodes here; that difficulty
is the point of the benchmark.

```bash
./scripts/download_madras.sh    # once; ~34 MB from Zenodo (10.5281/zenodo.13830435)

uv run python -m crowdnav.evaluate sim=dense_playback pedestrian=playback robot=orca
uv run python -m crowdnav.evaluate sim=high_dense pedestrian=playback robot=mppi eval.episodes=100
uv run python -m crowdnav.evaluate sim=low_dense pedestrian=playback robot=orca \
    eval.visualize=true eval.episodes=1
```

Scenes: `topview_1a`–`topview_1c`, `topview_2a`–`topview_2f` (all nine share one
camera site and case geometry). `sim=dense_playback` draws from all nine; three
density presets select subsets (median / p90 pedestrian density in the central
19.25 m² focus region):

| preset | scenes | density med / p90 [ped/m²] | `human_num` |
|---|---|---|---|
| `sim=high_dense` | 2a, 2b | 1.2–1.8 / 2.4–2.5 | 122 |
| `sim=middle_dense` | 1a, 1b, 2c | 1.1–1.35 / 1.45–1.6 | 73 |
| `sim=low_dense` | 1c, 2d, 2e, 2f | 0.3–0.83 / 0.6–1.15 | 50 |

Pedestrian bodies use `humans.radius: 0.2` (≈ real shoulder half-width) instead of
the repo-default 0.3: recorded nearest-neighbor distances are 0.50–0.60 m, so 0.3 m
bodies would overlap constantly and leave no physically traversable gap.
The LargeView sequences of the dataset are not supported (up to ~600 concurrent
pedestrians, tracks with frame gaps).

</details>

## Robot policies

The methods under study. Select with `robot=<name>`; each has a config in
`configs/robot/` documenting its parameters.

| `robot=` | method | type | checkpoint |
|---|---|---|---|
| `orca` | ORCA reactive baseline | rule-based | – |
| `social_force` | Social Force | rule-based | – |
| `mppi` | Sampling-based MPC (MPPI) | MPC | – |
| `gst_mppi` | MPPI + GST trajectory predictor for humans | MPC + learned predictor | GST predictor (`download_models.sh`) |
| `sarl` | SARL (Chen et al., ICRA 2019), attention value network + deep V-learning | RL | included (`models/sarl/`) |
| `attn_gst_rl` | CrowdNav++ (Liu et al., ICRA 2023), attention graph + GST prediction, PPO | RL | `download_models.sh` |
| `attn_gst_rl_no_pred` | attn_gst_rl without prediction (DSRNN-style ablation) | RL | train it yourself |

```bash
# run mppi
uv run python -m crowdnav.evaluate robot=mppi
# run sarl (checkpoint trained with this repo on the default 20-pedestrian crowd)
uv run python -m crowdnav.evaluate robot=sarl robot.checkpoint=models/sarl/num_20_invisible_robot/rl_model.pth
# run attn gst rl
uv run python -m crowdnav.evaluate robot=attn_gst_rl robot.checkpoint=models/attn_gst_rl/GST_predictor_rand/checkpoints/41665.pt
```

RL policies need `robot.checkpoint=...`. `./scripts/download_models.sh` fetches the GST
predictor (`models/gst_predictor/`) and the original CrowdNav++ checkpoint
(`models/attn_gst_rl/`); both are git-ignored. Two SARL value networks trained with this
repository ship in git (~0.4 MB each): `models/sarl/num_20_invisible_robot/rl_model.pth`
(default sim: 20 pedestrians, randomized attributes) and
`models/sarl/num_5_invisible_robot/rl_model.pth` (the classic setting — evaluate it with
`sim.human_num=5 sim.randomize_attributes=false`). The no-prediction ablation has no
published checkpoint — train it as described under [Training](#training).

| `orca` | `social_force` | `mppi` |
|:---:|:---:|:---:|
| <img src="docs/videos/rob/orca.gif" width="260"/> | <img src="docs/videos/rob/social_force.gif" width="260"/> | <img src="docs/videos/rob/mppi.gif" width="260"/> |
| **`gst_mppi`** | **`sarl`** | **`attn_gst_rl`** |
| <img src="docs/videos/rob/gst_mppi.gif" width="260"/> | <img src="docs/videos/rob/sarl.gif" width="260"/> | <img src="docs/videos/rob/attn_gst_rl.gif" width="260"/> |

*MPPI-family overlays — green: optimal trajectory, blue: weighted samples,
orange: pedestrian predictions.*

> **`gst_mppi` vs `mppi` defaults.** `gst_mppi` plans over 5 steps (1.25 s, the GST
> prediction length) and widens its safety margin by the GST predictive std
> (`uncertainty_weight: 1.0`); `mppi` keeps a 16-step (4 s) constant-velocity horizon.
> On the default ORCA crowd (seed 425, 100 episodes, `eval.num_workers=1`) that gives
> success / collision / timeout of 0.91 / 0.07 / 0.02 (nav time 20.4 s) for `gst_mppi`
> and 0.79 / 0.21 / 0.00 (14.3 s) for `mppi`. Most of that gap comes from the shorter
> horizon, not from the learned predictor: at the same horizon, `mppi` scores
> 0.96 / 0.04 / 0.00 (`robot.params.horizon=5`), and the GST and constant-velocity
> predictions differ by only ~5 cm at 1 s on this crowd. Match the horizons when you
> compare the two predictors.

## Pedestrian models

How the simulated crowd moves. Select with `pedestrian=<name>` (default: `orca`);
parameters live under `pedestrian.params.*` (see `configs/pedestrian/`).

| `pedestrian=` | model | notes |
|---|---|---|
| `orca` | ORCA (RVO2) | collision-free by construction; default |
| `social_force` | Social Force | classic repulsion/attraction forces |
| `playback` | recorded trajectories | use with `sim=dataset_playback` or `sim=dense_playback` |

```bash
uv run python -m crowdnav.evaluate robot=orca pedestrian=social_force
uv run python -m crowdnav.evaluate robot=orca pedestrian=orca pedestrian.params.max_speed=1.5
```

`playback` pedestrians have no goals — they enter and leave with the
ETH recording:

| `orca` | `social_force` | `playback` |
|:---:|:---:|:---:|
| <img src="docs/videos/ped/orca.gif" width="260"/> | <img src="docs/videos/ped/social_force.gif" width="260"/> | <img src="docs/videos/ped/playback.gif" width="260"/> |

## Evaluation

`crowdnav.evaluate` runs any robot policy through the same deterministic episode
loop; pick the method, crowd, and environment with the config groups above:

```bash
uv run python -m crowdnav.evaluate robot=orca                     # 500 test episodes (default)
uv run python -m crowdnav.evaluate robot=mppi eval.episodes=100   # fewer episodes
uv run python -m crowdnav.evaluate robot=orca pedestrian=social_force sim.human_num=10
uv run python -m crowdnav.evaluate sim=dataset_playback pedestrian=playback robot=orca
```

Every eval run reports success / collision / timeout rates, nav time, path length,
intrusion metrics and average reward over all episodes, and writes them to
`outputs/<run>/metrics.json` (compare two runs exactly with
`uv run python scripts/compare_evals.py <run_a> <run_b>`).

`eval.num_workers=N` splits the episode range across N processes covering the exact
same deterministic test cases as a sequential run, so success/collision rates are
directly comparable (identical for deterministic policies; stochastic policies like
MPPI see a different sampling-noise sequence, within normal run-to-run variance):

```bash
uv run python -m crowdnav.evaluate robot=mppi eval.num_workers=8
```

<details>
<summary><b>Visualization</b></summary>

Combine `eval.visualize=true` with one episode; add `eval.test_case=<n>` to replay a
specific test case (episode numbers reported as collision/timeout cases in the eval
log can be passed here to inspect failures):

```bash
uv run python -m crowdnav.evaluate robot=mppi eval.visualize=true eval.episodes=1
uv run python -m crowdnav.evaluate robot=mppi eval.visualize=true eval.episodes=1 eval.test_case=42
```

What gets drawn is controlled by the `render` group (`configs/render/default.yaml`):
the sensor-range circle and FOV lines can be toggled, pedestrian predictions are drawn
as MPC-style trajectories (`render.prediction_style=circles` restores the legacy
per-step circles), and the MPPI policies additionally overlay their weighted-optimal
trajectory (green), top-N weighted samples (blue, alpha ∝ weight), and the human
predictions their cost saw (orange):

```bash
uv run python -m crowdnav.evaluate robot=mppi eval.visualize=true eval.episodes=1 \
    render.show_sensor_range=false render.mppi.num_sampled_trajs=30
```

To record instead of watching, set `eval.video=<path>.gif` (headless — no window; the
same render options apply). The comparison videos in this README are recorded this
way by [`scripts/record_videos.sh`](scripts/record_videos.sh), which fixes the
conditions (seed, test case, one episode) so methods stay comparable — give it a
name and overrides to record a new method under those exact conditions:

```bash
uv run python -m crowdnav.evaluate robot=mppi eval.episodes=1 eval.video=mppi.gif
./scripts/record_videos.sh                                     # re-record the full gallery
./scripts/record_videos.sh rob/my_method robot=my_method \
    robot.checkpoint=models/my_method/model.pt                 # docs/videos/rob/my_method.gif
```

> **Note**: in the README galleries, the environment and pedestrian videos show the
> default test case, while the robot gallery uses a harder case on which every
> shipped policy still succeeds. The pedestrian videos are crowd-only views
> (`render.show_robot=false`): the robot is hidden, and since it is invisible to
> pedestrians by default anyway (`robot.body.visible=false`), what you see is the
> pure crowd dynamics of each model. Pedestrians leave the scene when they reach
> their goal and the episode runs until everyone has left
> (`sim.run_until_humans_done=true`, with goal re-targeting disabled). Regenerate
> with [`./scripts/record_videos.sh`](scripts/record_videos.sh).

</details>

## Training

`crowdnav.train` dispatches to the trainer registered for the method:

```bash
uv run python -m crowdnav.train robot=attn_gst_rl robot.checkpoint=null
uv run python -m crowdnav.train robot=attn_gst_rl_no_pred robot.checkpoint=null train.num_processes=8
# SARL: imitation learning + deep V-learning; the classic setting is a 5-person crowd
uv run python -m crowdnav.train robot=sarl train=sarl sim.human_num=5 sim.randomize_attributes=false
```

Training metrics stream to [Weights & Biases](https://wandb.ai) from both trainers —
SARL: IL loss per epoch, per-episode value loss / epsilon / outcomes, periodic
validation, final test results; attn_gst_rl (PPO): losses, entropy, reward stats and
FPS per update, keyed by environment steps. The run name matches the hydra output
directory. Configure via `wandb.project=my-project wandb.entity=my-team`, or run
without a network / without wandb entirely:

```bash
uv run python -m crowdnav.train robot=sarl train=sarl wandb.mode=offline   # sync later
uv run python -m crowdnav.train robot=sarl train=sarl wandb.mode=disabled  # no tracking
```

Common overrides: `sim.human_num=10 sim.human_num_range=3 sim.randomize_attributes=false
robot.body.kinematics=unicycle pedestrian=social_force seed=1000`

## Configuration reference

Every key below is a Hydra override (`key=value` on the command line). Defaults are
what `configs/` ships; the resolved config of any run is saved to
`outputs/<run>/.hydra/config.yaml`.

<details>
<summary><b>Top level</b> (<code>configs/config.yaml</code>)</summary>

| key | default | meaning |
|---|---|---|
| `seed` | `425` | base seed; per-episode case seeds derive from it deterministically |
| `device` | `cpu` | device for the RL robot policies (`attn_gst_rl`, `sarl`) |
| `eval.episodes` | `500` | number of evaluation episodes |
| `eval.visualize` | `false` | render episodes live (combine with `eval.episodes=1`) |
| `eval.test_case` | `-1` | if >= 0, repeatedly run this one test case |
| `eval.num_workers` | `1` | split episodes across N processes (same deterministic cases) |
| `eval.video` | `null` | record the rendered episode(s) headlessly to this `.gif` path |
| `wandb.mode` | `online` | `online` / `offline` / `disabled` |
| `wandb.project` / `entity` / `group` | `crowdnav` / null / null | experiment tracking destination |

</details>

<details>
<summary><b>Simulation</b> (<code>sim=default|passing|crossing|dataset_playback|dense_playback|high_dense|middle_dense|low_dense</code>, <code>configs/sim/</code>)</summary>

| key | default | meaning |
|---|---|---|
| `sim.scenario` | `circle_crossing` | episode layout (`circle_crossing`, `passing`, `crossing`, `dataset_playback`, `dense_playback`) |
| `sim.time_limit` | `50` | seconds until an episode times out |
| `sim.time_step` | `0.25` | simulation step (s) |
| `sim.human_num` | `20` | pedestrian count (playback: max concurrent pedestrians) |
| `sim.human_num_range` | `0` | count sampled per episode in `human_num ± range` |
| `sim.circle_radius` | `8.49` | spawn circle radius (m) for circle_crossing |
| `sim.arena_size` | `6` | rendering extent (m) |
| `sim.corridor_length` / `sim.corridor_width` | `20` / `8` | corridor size (m) for `passing` / `crossing` |
| `sim.robot_travel` | `12` | robot start–goal distance along its corridor (m), `passing` / `crossing` |
| `sim.entrance_depth` | `2` | depth (m) of the buffer outside each corridor end where new pedestrians enter, `passing` / `crossing` |
| `sim.robot_spawn_clearance` | `2.0` | at reset no pedestrian starts closer than this to the robot (m), `passing` / `crossing` |
| `sim.randomize_attributes` | `true` | re-sample each human's `v_pref`/`radius` per episode |
| `sim.run_until_humans_done` | `false` | humans leave the scene on reaching their goal; the episode ends when all have left, not on robot events (crowd-showcase videos; needs both goal-changing flags off) |
| `sim.predict_steps` | `5` | future steps in the `graph_pred`/`graph_gst` observations |
| `sim.pred_timestep` | `0.25` | interval (s) between predicted frames |
| `sim.predict_method` | `truth` | `graph_pred` future source: `truth` or `const_vel` |
| `sim.val_size` / `sim.test_size` | `100` / `500` | deterministic case pool sizes |
| `sim.humans.radius` | `0.3` | pedestrian body radius (m) |
| `sim.humans.v_pref` | `1.0` | pedestrian preferred speed (m/s) |
| `sim.humans.visible` | `true` | pedestrians appear in the robot's observation |
| `sim.humans.fov` | `2.0` | pedestrian field of view, units of pi (2.0 = 360 deg) |
| `sim.humans.random_goal_changing` | `true` | pedestrians may retarget mid-episode (chance `goal_change_chance`) |
| `sim.humans.end_goal_changing` | `true` | pedestrians pick a new goal on arrival (chance `end_goal_change_chance`) |
| `sim.dataset.path` | `data/datasets` | (playback) ETH/UCY annotation directory |
| `sim.dataset.scenes` | `[eth]` | (playback) scenes to draw episodes from |
| `sim.dataset.min_people` | `5` | (playback) pedestrians required in the focus region for a valid case |

</details>

<details>
<summary><b>Robot</b> (<code>robot=&lt;method&gt;</code>, <code>configs/robot/</code>; method-specific <code>robot.params.*</code> / <code>robot.network.*</code> are documented in each yaml)</summary>

| key | default | meaning |
|---|---|---|
| `robot.body.radius` | `0.3` | robot radius (m) |
| `robot.body.v_pref` | `1.0` | robot max preferred speed (m/s) |
| `robot.body.visible` | `false` | pedestrians can see (and react to) the robot |
| `robot.body.fov` | `2.0` | robot field of view, units of pi |
| `robot.body.sensor_range` | `5` | robot sensor range (m) |
| `robot.body.kinematics` | `holonomic` | `holonomic` or `unicycle` |
| `robot.checkpoint` | method-specific | trained weights (`attn_gst_rl`, `sarl`) |
| `robot.obs.type` | method-specific | observation builder: `state`, `graph`, `graph_pred`, `graph_gst` |

</details>

<details>
<summary><b>Pedestrian model</b> (<code>pedestrian=&lt;name&gt;</code>, <code>configs/pedestrian/</code>)</summary>

| model | params (`pedestrian.params.*`) |
|---|---|
| `orca` | `neighbor_dist=10` `safety_space=0.15` `time_horizon=5` `time_horizon_obst=5` `max_speed=1.0` |
| `social_force` | `A=2.0` (strength) `B=1.0` (range) `KI=1.0` (goal relaxation) |
| `playback` | none (motion comes from the recording; use with `sim=dataset_playback`) |

</details>

<details>
<summary><b>Reward</b> (<code>configs/reward/default.yaml</code>)</summary>

| key | default | meaning |
|---|---|---|
| `reward.success_reward` | `10` | reward for reaching the goal |
| `reward.collision_penalty` | `-20` | penalty for a collision |
| `reward.discomfort_dist` | `0.25` | distance (m) at which closeness starts being penalized |
| `reward.discomfort_penalty_factor` | `10` | slope of the discomfort penalty |
| `reward.danger_zone` | `future` | discomfort by current distance (`circle`) or future-path intrusion (`future`, test only) |
| `reward.use_pred_penalty` | `false` | penalize intrusion into predicted positions (`graph_pred`) |
| `reward.gamma` | `0.99` | discount used for reward shaping/training |

</details>

<details>
<summary><b>Rendering</b> (<code>configs/render/default.yaml</code>, used with <code>eval.visualize=true</code>)</summary>

| key | default | meaning |
|---|---|---|
| `render.show_sensor_range` | `true` | dashed circle at the robot's sensor range |
| `render.show_fov_lines` | `true` | dashed FOV boundary lines (only when fov < 2π) |
| `render.prediction_style` | `trajectory` | human predictions as polylines, or `circles` (legacy) |
| `render.prediction_alpha` | `0.35` | opacity of the predicted human trajectories |
| `render.mppi.show_optimal_traj` | `true` | MPPI weighted-optimal robot trajectory |
| `render.mppi.num_sampled_trajs` | `10` | top-weighted MPPI trajectory samples to draw (0 = none) |
| `render.mppi.show_human_pred` | `true` | human trajectories the MPPI cost used |

</details>

**Training** (`train=ppo|sarl`, `configs/train/`): PPO — `num_processes=16`
`num_steps=30` `lr=4e-5` `num_env_steps=2e7` `ppo_epoch=5` `clip_param=0.2`
`entropy_coef=0.0` `save_interval=200` `resume=null`; SARL deep V-learning —
`il_episodes=3000` `il_epochs=50` `rl_learning_rate=0.001` `train_episodes=10000`
`epsilon_start/end/decay=0.5/0.1/4000` `capacity=100000` `resume=null`. See the
yaml comments for the full annotated list.

## Architecture

```
configs/            Hydra config groups: sim / reward / robot / pedestrian / train
crowdnav/
├── envs/           the simulator
│   ├── core/       agent physics (Robot/Human bodies), actions, states
│   ├── env.py      CrowdEnv (gymnasium)
│   ├── scenarios/  episode layouts (circle_crossing, passing, crossing, dataset_playback, dense_playback) — add new scenarios here
│   ├── vec_env.py  vectorized envs for training (method-agnostic)
│   ├── observations.py / rewards.py / rendering.py / visibility.py
├── pedestrian/     pedestrian policies (ORCA, social force, dataset playback) — simulated inside the env
├── robot/          the object of study: one method = one file or package
│   ├── base.py     RobotPolicy interface (the only contract methods share)
│   ├── orca.py-style files      small reactive baselines
│   ├── mppi/                    sampling-based MPC (generic MPPI solver + crowd-nav cost)
│   ├── attn_gst_rl/             CrowdNav++ (networks, PPO trainer, inference policy)
│   └── sarl/                    SARL (attention value network, deep V-learning trainer)
├── predictors/     GST trajectory predictor (inference only, shared across methods)
├── train.py        entry point: uv run python -m crowdnav.train (dispatches to the method's trainer)
└── evaluate.py     entry point: uv run python -m crowdnav.evaluate
models/             weights, outside the code tree (git-ignored except models/sarl/)
├── gst_predictor/  pretrained GST predictor weights (scripts/download_models.sh)
├── sarl/           SARL value networks trained with this repo (tracked)
└── <method>/       policy checkpoints per method (attn_gst_rl: scripts/download_models.sh)
```

Design rules:

- **The env never runs a robot policy.** Every robot policy implements
  `RobotPolicy.act(obs) -> action`; `crowdnav/evaluate.py` drives RL, ORCA, social
  force, and future MPC/MPPI/IL policies through the identical loop.
- **One method, one package.** Everything specific to a method — networks, trainer,
  inference wrapper, method-specific env wrappers — lives together under
  `crowdnav/robot/<method>/`. New methods start as a copy of an existing package.
- **Observation builders** (`graph`, `graph_pred`, `graph_gst`, `state`) decouple the
  simulator from any network architecture. Reactive/MPC policies use `state`
  (robot full state + human belief states); the attention networks use the graph formats.
- **Explicit name tables, no registration magic.** Each plugin family maps config
  names to classes in one visible dict: `SCENARIOS` (envs/scenarios/\_\_init\_\_.py),
  `OBSERVATION_BUILDERS` (envs/observations.py), `PEDESTRIAN_POLICIES`
  (pedestrian/\_\_init\_\_.py), `ROBOT_POLICIES` (robot/\_\_init\_\_.py),
  `TRAINERS` (train.py).
- **Dependencies point one way:** envs/core → pedestrian → envs → robot/<method> →
  train/evaluate. The shared layer (envs, predictors, base.py, evaluate loop) never
  imports from a method package.

## Adding a new method

Simple, non-trained policy (e.g. a plain MPC):

1. Create `crowdnav/robot/mpc.py`, subclass `RobotPolicy`, set
   `obs_type = "state"`, implement `act(obs)`, and add the class to the
   `ROBOT_POLICIES` table in `crowdnav/robot/__init__.py`.
2. Add `configs/robot/mpc.yaml` (name, params, body, obs type).
3. `uv run python -m crowdnav.evaluate robot=mpc` — no other code changes.
4. Optional: `./scripts/record_videos.sh rob/mpc robot=mpc` records its comparison
   video under the same conditions as the gallery above.

Trained or multi-file method (e.g. your own RL/IL/MPPI variant): copy an existing
method package (`crowdnav/robot/attn_gst_rl/` is the template — `inference.py` for
the RobotPolicy, `train.py` for the trainer), modify it freely without touching the
original, then register the policy class in `ROBOT_POLICIES` and the trainer in
`TRAINERS` (crowdnav/train.py), and add its `configs/robot/<method>.yaml`.

Pedestrian policies and scenarios work the same way via their name tables and
`configs/pedestrian/`.

Working with an AI coding agent? The project rules live in [`CLAUDE.md`](CLAUDE.md) and
the step-by-step playbooks for the tasks above in `.claude/skills/`;
[`AGENTS.md`](AGENTS.md) and `.github/copilot-instructions.md` point Codex, GitHub
Copilot and other agents at the same files.

## Verification

`uv run pytest tests/` covers the env (all observation formats, determinism per test
case, variable crowd size, unicycle kinematics) and the policy registries; CI runs
lint + tests.

Regression against the original codebase: the original `GST_predictor_rand` checkpoint
(41665.pt, fetched by `./scripts/download_models.sh`) evaluated on this rebuild reproduces the original test log
(`models/attn_gst_rl/GST_predictor_rand/test/test_41665.pt.log`) within sampling error —
see that log vs `uv run python -m crowdnav.evaluate robot=attn_gst_rl`.

## Credits

Simulator and networks are derived from
[CrowdNav_Prediction_AttnGraph](https://github.com/Shuijing725/CrowdNav_Prediction_AttnGraph)
(S. Liu, P. Chang, Z. Huang, N. Chakraborty, K. Hong, W. Liang, D. Livingston McPherson,
J. Geng, K. Driggs-Campbell, "Intention Aware Robot Crowd Navigation with Attention-Based
Interaction Graph", ICRA 2023) and the GST predictor from
[tedhuang96/gst](https://github.com/tedhuang96/gst). The SARL method is ported from the
original [CrowdNav](https://github.com/vita-epfl/CrowdNav) (C. Chen, Y. Liu, S. Kreiss,
A. Alahi, "Crowd-Robot Interaction: Crowd-aware Robot Navigation with Attention-based
Deep Reinforcement Learning", ICRA 2019). The MPPI solver is derived from
[mppi_playground](https://github.com/kohonda/mppi_playground) (Kohei Honda).
The dataset-playback scenario ports
the data pipeline of [HiCrowd](https://github.com/test-bai-cpu/HiCrowd) /
[dataset-crowd-simulation](https://github.com/allanwangliqian/dataset-crowd-simulation),
and the ETH/UCY recordings it replays are academic datasets (Pellegrini et al., ICCV 2009;
Lerner et al., CGF 2007). Please cite the relevant papers if you use this code; third-party
copyright notices are collected in [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).
