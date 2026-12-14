---
name: add-pedestrian-policy
description: Add a new pedestrian (crowd) behavior model to the simulator — e.g. a new social-force variant, learned pedestrian model, or replay source. Use whenever implementing or porting a policy that drives the simulated humans (not the robot; for that use add-robot-policy).
---

# Add a pedestrian policy

Pedestrian policies are part of the environment: `CrowdEnv` calls `predict()` for every
human at every step. They are deliberately independent from robot policies — never import
from `crowdnav/robot/`.

## Steps

1. **Copy the nearest neighbor** in `crowdnav/pedestrian/`: analytic → `social_force.py`
   or `orca.py`; trajectory replay → `playback.py`.
2. **Implement the interface** (`crowdnav/pedestrian/base.py`): subclass `PedestrianPolicy`,
   implement `predict(state: JointState) -> ActionXY` (humans are always holonomic).
   The constructor is called as `Policy(time_step=..., **params)` — every key under
   `params:` in the config must be a constructor kwarg.
3. **Register**: add `"<name>": <Class>` to `PEDESTRIAN_POLICIES` in
   `crowdnav/pedestrian/__init__.py`.
4. **Config**: create `configs/pedestrian/<name>.yaml` with `name: <name>` and a `params:`
   block (see `social_force.yaml` for the minimal shape).
5. **Verify**: `uv run python -m crowdnav.evaluate robot=orca pedestrian=<name> eval.episodes=5`,
   then watch one episode with `eval.visualize=true eval.episodes=1`. Run the `smoke-test` skill.

## Constraints

- One env step calls `predict()` once per human — keep per-call cost low and note it if the
  model is slow (document the cost, do not hide it).
- Learned models: checkpoints go under `models/<name>/`; ported reference code stays
  verbatim (add files to ruff's `extend-exclude`), with verbatim-vs-adapted deltas
  documented in the module docstring and a fidelity test in `tests/` comparing against the
  original implementation's outputs.
- Respect determinism: any stochasticity must come from seeded RNGs so equal-seed eval
  runs stay reproducible (see CLAUDE.md: fair comparison).
