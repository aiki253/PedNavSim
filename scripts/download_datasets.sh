#!/usr/bin/env bash
# Download every dataset used by the replay scenarios into data/datasets/:
#   - ETH/UCY annotations for sim=dataset_playback   (scripts/download_eth_ucy.sh, ~3 MB)
#   - MADRAS TopView trajectories for sim=dense_playback and its density presets
#     (scripts/download_madras.sh, ~34 MB)
# Run the individual scripts instead if you only need one of the two.
set -euo pipefail

"$(dirname "$0")/download_eth_ucy.sh"
"$(dirname "$0")/download_madras.sh"
