---
name: add-robot-policy
description: Add a new robot navigation method (RL, MPC, reactive, IL) to the repo the standard way. Use whenever implementing or porting a new robot policy. For simulated humans use add-pedestrian-policy; for episode layouts use add-scenario.
---

# Add a robot policy

One method = one file or package under `crowdnav/robot/`. Start by copying the closest
existing method; extract shared abstractions only when the same code needs fixing in three
places.

## Steps

1. **Copy the nearest neighbor**: reactive/analytic → single file like `robot/orca.py`;
   sampling MPC → `robot/mppi/`; learned → package like `robot/sarl/` or `robot/attn_gst_rl/`
   (networks + trainer + inference policy together in the package).
2. **Implement the interface** (`crowdnav/robot/base.py`): subclass `RobotPolicy`, set
   `obs_type` (`state` for reactive/MPC — robot full state + human belief states; `graph`,
   `graph_pred`, `graph_gst` for attention networks) and `trainable`; implement
   `act(obs) -> ActionXY/ActionRot or np.ndarray(2,)`; clear internal state in `reset()`.
3. **Register**: add `"<name>": <Class>` to `ROBOT_POLICIES` in `crowdnav/robot/__init__.py`.
4. **Config**: create `configs/robot/<name>.yaml` — copy the shape of `orca.yaml` (reactive)
   or `mppi.yaml`: `name`, `obs.type`, `checkpoint`, `params` (method hyperparameters),
   `body` (radius / v_pref / fov / sensor_range / kinematics).
5. **If trainable**: register the trainer in `TRAINERS` (`crowdnav/train.py`) and add
   `configs/train/<name>.yaml`; checkpoints go under `models/<name>/` (git-ignored).
6. **Verify**: `uv run python -m crowdnav.evaluate robot=<name> eval.episodes=5`, then
   watch one episode with `eval.visualize=true eval.episodes=1`. Run the `smoke-test` skill.

## Constraints

- The shared layer (`envs/`, `predictors/`, `robot/base.py`, `evaluate.py`) must never import
  from a method package. Method-specific env wrappers live inside the method package.
- Do not modify the eval loop for one method; if the method truly needs a new observation
  format, add a builder to `OBSERVATION_BUILDERS` (`envs/observations.py`) instead.
- When porting reference code, keep ported files verbatim (add them to ruff's
  `extend-exclude`), document verbatim-vs-adapted deltas in the module docstring, and prove
  fidelity against the original implementation where feasible (see CLAUDE.md).
