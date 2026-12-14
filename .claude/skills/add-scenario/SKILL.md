---
name: add-scenario
description: Add a new episode layout (scenario) to the simulator — where the robot and humans start, their goals, and how the population evolves. Use for new crossing patterns, corridor/room layouts, or new dataset replay sources.
---

# Add a scenario

A scenario generates episodes: initial robot/human placement, goal updates, and (optionally)
population management. It is a plain class — there is no base class; match the duck-typed
interface of the existing ones.

## Steps

1. **Copy the nearest neighbor** in `crowdnav/envs/scenarios/`: synthetic layout →
   `circle_crossing.py`; replay of recorded trajectories → `dataset_playback.py`.
2. **Implement the interface** (see `circle_crossing.py`):
   - class attribute `manages_population` (`False` = the env spawns/removes humans;
     `True` = the scenario controls who exists when, like dataset playback),
   - `build(cls, config)` classmethod pulling its parameters from the config,
   - `spawn_robot(robot)`, `spawn_human(human, robot, humans)`,
     `update_human_goal(human, robot, humans)`.
   - optional: `walls` — static wall segments `((x0, y0), (x1, y1))`; the env makes them
     physical (pedestrians avoid and cannot cross them, a robot touching one collides,
     the `state` observation reports them; see `passing.py`) — and `render_bounds`
     `(xmin, xmax, ymin, ymax)` for the rendering extent.
3. **Determinism rule**: use the **global numpy RNG** (`np.random.*`) for all sampling —
   the env seeds it per episode with the deterministic case seed. Do not create private
   RNGs or read entropy elsewhere, or equal-seed runs stop being comparable.
4. **Register**: add `"<name>": <Class>` to `SCENARIOS` in
   `crowdnav/envs/scenarios/__init__.py`.
5. **Config**: create `configs/sim/<name>.yaml` with `scenario: <name>` plus the sim
   parameters your `build()` reads (copy `default.yaml` or `dataset_playback.yaml` as the
   base — the env also reads `time_limit`, `time_step`, `human_num`, `test_size`, etc.).
6. **Verify**: `uv run python -m crowdnav.evaluate sim=<name> robot=orca eval.episodes=5`,
   then watch one episode with `eval.visualize=true eval.episodes=1`. Confirm the same
   `eval.test_case=N` reproduces the identical episode twice. Run the `smoke-test` skill.

## Constraints

- Scenarios must not know about robot policies; they only place bodies and set goals.
- Keep placement collision-free at spawn time (respect `discomfort_dist` like
  `circle_crossing` does) unless replaying real data, where recorded positions win.
- If the scenario needs external data, add a download script under `scripts/` and fail
  fast with a clear message when the data is missing (see CLAUDE.md: no silent fallbacks) —
  `dataset_playback` + `scripts/download_eth_ucy.sh` is the model.
