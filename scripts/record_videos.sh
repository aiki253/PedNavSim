#!/usr/bin/env bash
# Record the README comparison videos under identical, standard conditions
# (seed=425, 1 episode, deterministic test case, default sim config).
# Videos are grouped as docs/videos/{env,ped,rob}/<name>.gif.
#
# Usage:
#   ./scripts/record_videos.sh                      # full standard gallery -> docs/videos/
#   ./scripts/record_videos.sh NAME [OVERRIDES...]  # one video for a new method, recorded at
#                                                   # ROBOT_CASE (NAME may include the subdir,
#                                                   # e.g. rob/my_method)
#
# Examples:
#   ./scripts/record_videos.sh rob/my_method robot=my_method robot.checkpoint=models/my_method/model.pt
#   TEST_CASE=42 ./scripts/record_videos.sh rob/mppi_tuned robot=mppi robot.params.num_samples=4096
set -euo pipefail
cd "$(dirname "$0")/.."

OUT_DIR=docs/videos
# Test cases (all with seed=425):
#   ENV_CASE / PED_CASE — the default showcase case.
#   ROBOT_CASE — picked so that ALL shipped robot policies reach the goal on it
#   (the gallery compares successful runs, not failure modes) while still being
#   challenging: the reactive baselines (orca, social_force) need ~40 s of
#   detours on it where the predictive methods cut through in ~11 s.
ENV_CASE=0
PED_CASE=0
ROBOT_CASE=71

record() {
  local name=$1 case=$2
  shift 2
  echo "=== recording $name (case $case) ==="
  uv run python -m crowdnav.evaluate "$@" seed=425 eval.episodes=1 \
    "eval.test_case=$case" "eval.video=$OUT_DIR/$name.gif"
}

# single-video mode: record NAME with the given overrides under the robot-gallery conditions
if [[ $# -gt 0 ]]; then
  name=$1
  shift
  record "$name" "${TEST_CASE:-$ROBOT_CASE}" "$@"
  exit 0
fi

if [[ ! -d data/datasets ]]; then
  echo "data/datasets not found — run ./scripts/download_eth_ucy.sh first" >&2
  echo "(needed for the dataset_playback video)" >&2
  exit 1
fi
if [[ ! -d data/datasets/madras_dataset ]]; then
  echo "data/datasets/madras_dataset not found — run ./scripts/download_madras.sh first" >&2
  echo "(needed for the dense_playback video)" >&2
  exit 1
fi

# environments
record env/circle_crossing "$ENV_CASE" robot=orca
record env/passing "$ENV_CASE" sim=passing robot=orca
record env/crossing "$ENV_CASE" sim=crossing robot=orca
record env/dataset_playback "$ENV_CASE" sim=dataset_playback pedestrian=playback robot=orca
# middle_dense + case 7 instead of the full config + ENV_CASE: orca fails most
# dense_playback episodes (on case 0 it collides within seconds), which makes a
# useless showcase; middle_dense case 7 is a clean against-the-flow run where orca
# detours south and then threads through the crowd to the goal
record env/dense_playback 7 sim=middle_dense pedestrian=playback robot=orca

# pedestrian models: crowd-only views — the robot is hidden from the rendering
# (it is invisible to the pedestrians by default, so the crowd ignores it anyway)
# and the episode runs until every pedestrian reached its goal (goal re-targeting
# is disabled so "done" is well-defined)
PED=(
  robot=orca render.show_robot=false
  sim.run_until_humans_done=true
  sim.humans.random_goal_changing=false sim.humans.end_goal_changing=false
  sim.time_limit=100  # backstop: slow social-force pedestrians need >50 s to settle
)
record ped/orca "$PED_CASE" "${PED[@]}"
record ped/social_force "$PED_CASE" "${PED[@]}" pedestrian=social_force
# playback pedestrians have no goals (they enter/leave with the recording), so the
# crowd-done mode does not apply; the episode ends with the robot's task as usual
record ped/playback "$PED_CASE" robot=orca render.show_robot=false \
  sim=dataset_playback pedestrian=playback

# robot policies (default crowd: 20 ORCA pedestrians)
record rob/orca "$ROBOT_CASE" robot=orca
record rob/social_force "$ROBOT_CASE" robot=social_force
record rob/mppi "$ROBOT_CASE" robot=mppi
record rob/gst_mppi "$ROBOT_CASE" robot=gst_mppi
# the tracked 20-pedestrian SARL value network; override with SARL_CKPT=<path>
record rob/sarl "$ROBOT_CASE" robot=sarl \
  "robot.checkpoint=${SARL_CKPT:-models/sarl/num_20_invisible_robot/rl_model.pth}"
record rob/attn_gst_rl "$ROBOT_CASE" robot=attn_gst_rl \
  robot.checkpoint=models/attn_gst_rl/GST_predictor_rand/checkpoints/41665.pt
