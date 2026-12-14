---
name: regression-check
description: Prove a change is behavior-preserving by running the exact same evaluation before and after it. Use before completing any change that could affect simulation, policy, observation, or reward behavior, and before deleting/replacing legacy code.
---

# Regression check (equal-condition before/after comparison)

Goal: identical eval numbers before and after the change. Any difference is a behavior
change — report it as such; never rationalize it away or adjust conditions until it matches.

## Procedure

1. Pick the policies to evaluate based on what changed:
   - `crowdnav/envs/` (core, env.py, observations, rewards, scenarios, vec_env): `orca`,
     `social_force`, `mppi`, plus `attn_gst_rl` if a checkpoint exists under `models/attn_gst_rl/`.
   - `crowdnav/robot/<method>/` only: that method.
   - `crowdnav/pedestrian/<policy>` only: `robot=orca pedestrian=<policy>`.
   - `crowdnav/predictors/`: `gst_mppi` and `attn_gst_rl`.
2. Fix the command. Same seed (default), sequential, enough episodes:

   ```bash
   uv run python -m crowdnav.evaluate robot=<policy> eval.episodes=100 eval.num_workers=1
   ```

   100 episodes for iteration; 500 for the final proof before declaring done. For MPPI pin
   `robot.params.device=cpu` on both sides (GPU kernels are not bit-deterministic).
   Each run writes `outputs/<timestamp>_evaluate/metrics.json` — note the printed path.
3. Run the **after** version (working tree with your change).
4. Run the **before** version: `git stash` → same command → `git stash pop`.
   (If the change is already committed, use `git worktree add` at the parent commit
   instead — never reset the user's branch.)
5. Compare the two runs mechanically — do not eyeball logs:

   ```bash
   uv run python scripts/compare_evals.py outputs/<before_run> outputs/<after_run>
   ```

   Exit 0 = identical, 1 = different (per-field diff is printed), 2 = not comparable
   (unequal episode counts — fix the conditions, never compare anyway).
   Note: `uv run pytest tests/test_regression.py` also pins short golden evals for every
   policy family and catches most regressions for free — but it is not a substitute for
   this check at real episode counts.

## Verdict

- **Identical** (expected for a pure refactor — all evals are seeded and deterministic,
  including MPPI): report the numbers and the command used.
- **Different**: the change is not behavior-preserving. Report exactly which metrics and which
  case indices diverged (inspect one with `eval.visualize=true eval.episodes=1 eval.test_case=<n>`).
  Only the user decides whether the new behavior is acceptable.
- If the change is *intended* to alter behavior, still run both sides and report the delta —
  that is the result, not a failure.
