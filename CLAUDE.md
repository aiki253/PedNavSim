# CLAUDE.md

Research base for robot navigation in pedestrian crowds. One Gymnasium simulator, one
`RobotPolicy` interface, one evaluation loop — RL / MPC / reactive methods are compared by
swapping Hydra config groups. Python 3.11+, PyTorch 2.x, managed with uv.

## Commands

- Setup: `uv sync` (also builds the RVO2/ORCA backend — no manual steps).
- Test: `uv run pytest` · Lint: `uv run ruff check`. Always `uv run`, never pip/venv directly.
- Evaluate: `uv run python -m crowdnav.evaluate robot=orca eval.episodes=100`
  - Robots: `orca | social_force | mppi | gst_mppi | sarl | attn_gst_rl` (see `configs/robot/`).
  - Pedestrians: `pedestrian=orca | social_force | playback`.
  - RL policies need `robot.checkpoint=...`. All of `models/` is git-ignored;
    `./scripts/download_models.sh` fetches the GST predictor (`models/gst_predictor/`, needed by
    `gst_mppi` / `attn_gst_rl`) and the original CrowdNav++ checkpoint (`models/attn_gst_rl/`).
    Only the SARL value networks under `models/sarl/` are tracked.
  - Visualize one case: `eval.visualize=true eval.episodes=1 [eval.test_case=N]`.
  - ETH/UCY replay: `sim=dataset_playback pedestrian=playback` (run `./scripts/download_eth_ucy.sh` once).
  - Corridor flows (synthetic, constant population): `sim=passing` (bidirectional corridor) ·
    `sim=crossing` (two perpendicular corridors, four flows). Both have physical walls
    (`env.walls`; robot contact = collision; only the `state` observation carries them).
  - MADRAS dense-crowd replay (Lyon, up to ~4 ped/m²): `sim=dense_playback pedestrian=playback`
    (run `./scripts/download_madras.sh` once). Density-tier subsets:
    `sim=high_dense | middle_dense | low_dense`.
- Train: `uv run python -m crowdnav.train robot=attn_gst_rl robot.checkpoint=null`
  (SARL: `robot=sarl train=sarl sim.human_num=5 sim.randomize_attributes=false`). Metrics go to wandb.
- Every run writes to `outputs/<timestamp>_<job>/` and is reproducible from its `.hydra/config.yaml`.
  Eval runs also write `metrics.json` there; compare two runs exactly with
  `uv run python scripts/compare_evals.py <run_a> <run_b>` (exit 0 = identical).
- Global seed: `seed=425` (default). Eval test cases are deterministic per episode index.

## Architecture

- `crowdnav/envs/` simulator (`env.py` = CrowdEnv, `core/` agent physics, `scenarios/` layouts,
  `observations.py` / `rewards.py` / `rendering.py`); `crowdnav/pedestrian/` crowd policies
  (run inside the env); `crowdnav/robot/` the methods under study; `crowdnav/predictors/`
  shared GST predictor (inference only); `crowdnav/train.py` / `evaluate.py` entry points.
- Plugin registries are explicit dicts — register new components there, no magic:
  `ROBOT_POLICIES` (robot/__init__.py), `PEDESTRIAN_POLICIES` (pedestrian/__init__.py),
  `SCENARIOS` (envs/scenarios/__init__.py), `OBSERVATION_BUILDERS` (envs/observations.py),
  `TRAINERS` (train.py). Each needs a matching config in `configs/<group>/<name>.yaml`.
- Rules: the env never runs a robot policy (evaluate.py drives everything through
  `RobotPolicy.act(obs)`); one method = one file/package under `robot/<method>/`; dependencies
  point one way (envs/core → pedestrian → envs → robot/<method> → train/evaluate) — the shared
  layer never imports from a method package; new methods start as a copy of an existing one.

## No silent fallbacks (CRITICAL — academic research code)

- Fail fast. On missing data, unexpected NaN, missing files, or solver failure: `raise` with a
  traceback. Never `except: pass`, never warn-and-continue, never substitute dummy values
  (`0`, `None`, last valid value) to keep a computation going.
- If a retry/fallback seems genuinely warranted (e.g. transient I/O), ask the user **before**
  writing it: where the error occurs, and raise vs. the specific fallback you propose.

## Fair comparison (CRITICAL)

- Compare only under identical conditions: same seed, same episodes, same sim config, same
  `eval.num_workers` (sampling noise depends on it — use 1 for comparisons).
- Baselines run at their default configs; never weaken one side. No cherry-picking: always
  report success / collision / timeout rates and nav time together, over all episodes run.
- Report failures as failures. Never present a result as working when it isn't.

## Code fidelity

- Files in ruff's `extend-exclude` (pyproject.toml) are verbatim ports from the original
  repos (attn_gst_rl networks/PPO, `predictors/gst_model`) — do not
  reformat or "improve" them.
- Any behavior-touching change needs an equal-condition before/after eval (skill:
  `regression-check`) before it's done; run `smoke-test` before reporting done. Before
  deleting/replacing legacy code, state what was copied vs. changed and show that comparison.
- SARL keeps paper-faithful deep V-learning. attn_gst_rl training is high-variance: a flat
  run is not a pipeline bug by default; consider restarting only after ~5M steps without progress.
- Experiment log: `EXPERIMENTS.md` (git-ignored, local only — never commit it or quote it in
  public artifacts like PRs/issues). Read it before starting training/eval experiments; when an
  experiment yields a conclusion, append a dated entry (command, numbers, decision).
