---
name: smoke-test
description: Minimal verification after changing code in this repo — lint, tests, and a few short evaluations scoped to what changed. Run before reporting any code change as done. For behavior-preservation proof use regression-check instead.
---

# Smoke test

Checks that the code runs end-to-end. It does NOT prove behavior preservation — that is
`regression-check`. Never skip a failing step; report failures verbatim.

## Always

```bash
uv run ruff check
uv run pytest
```

## Then, scoped short evals (~5 episodes each)

| Changed area | Run |
|---|---|
| `envs/` (core, env.py, observations, rewards, vec_env) | `orca`, `mppi`, and `attn_gst_rl` if checkpoint exists |
| `envs/scenarios/dataset_playback.py` or `pedestrian/playback` | dataset playback command below |
| `robot/<method>/` | that method only |
| `pedestrian/<policy>` | `robot=orca pedestrian=<policy>` |
| `predictors/` | `gst_mppi` |
| `train.py` / a trainer | short training run below |

```bash
uv run python -m crowdnav.evaluate robot=orca eval.episodes=5
uv run python -m crowdnav.evaluate robot=mppi eval.episodes=5
# only if models/attn_gst_rl/GST_predictor_rand/checkpoints/41665.pt exists:
uv run python -m crowdnav.evaluate robot=attn_gst_rl eval.episodes=5 \
    robot.checkpoint=models/attn_gst_rl/GST_predictor_rand/checkpoints/41665.pt
# dataset playback (needs data/: ./scripts/download_datasets.sh)
uv run python -m crowdnav.evaluate sim=dataset_playback pedestrian=playback robot=orca eval.episodes=5
```

Trainer changes — verify a few updates complete and losses are finite, then stop it:

```bash
uv run python -m crowdnav.train robot=attn_gst_rl robot.checkpoint=null wandb.mode=disabled
```

## Pass criteria

Every command exits cleanly with plausible metrics printed (success/collision/timeout rates
summing to 1). Any exception, NaN, or hang is a failure to fix or report — never paper over
it (see CLAUDE.md: no silent fallbacks).
