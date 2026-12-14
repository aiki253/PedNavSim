#!/usr/bin/env bash
# Download the MADRAS Festival-of-Lights dense-crowd trajectories used by the
# dense_playback scenario, from Zenodo (https://doi.org/10.5281/zenodo.13830435,
# CC-BY 4.0). Dataset paper: Dufour et al., "Dense Crowd Dynamics and Pedestrian
# Trajectories: A Multiscale Field Dataset from the Festival of Lights in Lyon",
# Scientific Data 12, 718 (2025), https://doi.org/10.1038/s41597-025-04732-3.
#
# Only the TopView_trajectories/ sequences (zenith camera over Place des Terreaux,
# 30 fps, local meter coordinates) are extracted — that is all the loader in
# crowdnav/envs/scenarios/dense_playback.py reads. Total download is ~34 MB.
# (scripts/download_datasets.sh fetches this and ETH/UCY together.)
set -euo pipefail

dest="$(dirname "$0")/../data/datasets/madras_dataset"
url="https://zenodo.org/records/13830435/files/Data_Madras.zip?download=1"

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

curl -sfL "$url" -o "$tmp/Data_Madras.zip"
mkdir -p "$dest/TopView_trajectories"
unzip -q -o -j "$tmp/Data_Madras.zip" "Data_Madras/TopView_trajectories/*" \
    -d "$dest/TopView_trajectories"

echo "MADRAS TopView trajectories downloaded to $dest"
