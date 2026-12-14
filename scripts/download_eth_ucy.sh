#!/usr/bin/env bash
# Download the ETH (BIWI) and UCY pedestrian trajectory annotations used by the
# dataset_playback scenario, from the OpenTraj collection
# (https://github.com/crowdbotp/OpenTraj — original sources: ETH BIWI walking
# pedestrians dataset; UCY "Crowds by example"). The original distribution sites
# are offline; OpenTraj mirrors the raw annotation files.
#
# Layout matches HiCrowd / dataset-crowd-simulation's loader (see
# crowdnav/envs/scenarios/dataset_playback.py). Total download is ~3 MB.
# (scripts/download_datasets.sh fetches this and MADRAS together.)
set -euo pipefail

dest="$(dirname "$0")/../data/datasets"
base="https://raw.githubusercontent.com/crowdbotp/OpenTraj/master/datasets"

mkdir -p "$dest"/ewap_dataset/seq_eth "$dest"/ewap_dataset/seq_hotel \
    "$dest"/ucy_dataset/zara/data_zara \
    "$dest"/ucy_dataset/university_students/data_university_students

curl -sf "$base/ETH/seq_eth/obsmat.txt" -o "$dest/ewap_dataset/seq_eth/obsmat.txt"
curl -sf "$base/ETH/seq_eth/H.txt" -o "$dest/ewap_dataset/seq_eth/H.txt"
curl -sf "$base/ETH/seq_hotel/obsmat.txt" -o "$dest/ewap_dataset/seq_hotel/obsmat.txt"
curl -sf "$base/ETH/seq_hotel/H.txt" -o "$dest/ewap_dataset/seq_hotel/H.txt"
curl -sf "$base/UCY/zara01/annotation.vsp" -o "$dest/ucy_dataset/zara/data_zara/crowds_zara01.vsp"
curl -sf "$base/UCY/zara02/annotation.vsp" -o "$dest/ucy_dataset/zara/data_zara/crowds_zara02.vsp"
curl -sf "$base/UCY/zara03/annotation.vsp" -o "$dest/ucy_dataset/zara/data_zara/crowds_zara03.vsp"
curl -sf "$base/UCY/students03/annotation.vsp" \
    -o "$dest/ucy_dataset/university_students/data_university_students/students003.vsp"
curl -sf "$base/UCY/students01/annotation.vsp" \
    -o "$dest/ucy_dataset/university_students/data_university_students/students001.vsp"

echo "datasets downloaded to $dest"
