#!/usr/bin/env bash
# Download the pretrained weights published with CrowdNav_Prediction_AttnGraph
# (https://github.com/Shuijing725/CrowdNav_Prediction_AttnGraph, MIT, Copyright (c)
# 2023 Shuijing Liu) into models/ (git-ignored):
#   - models/gst_predictor/  GST trajectory predictor (two variants, ~0.8 MB each);
#                            required by robot=attn_gst_rl and robot=gst_mppi
#   - models/attn_gst_rl/GST_predictor_rand/  the CrowdNav++ policy checkpoint
#                            (41665.pt, ~10 MB) and its original test log
# Files are fetched from a pinned upstream commit and verified against SHA-256
# checksums; a mismatch aborts. Total download is ~12 MB.
set -euo pipefail

dest="$(cd "$(dirname "$0")/.." && pwd)/models"
commit=390773137be04ed14e27620dc5fd7c5e1a5b1f62
base="https://raw.githubusercontent.com/Shuijing725/CrowdNav_Prediction_AttnGraph/$commit"

if command -v sha256sum >/dev/null; then
  sha256() { sha256sum "$1" | cut -d' ' -f1; }
else
  sha256() { shasum -a 256 "$1" | cut -d' ' -f1; }
fi

# fetch SRC (path in the upstream repo) to DST (path under models/) and verify it
fetch() {
  local src=$1 dst=$dest/$2 expected=$3 actual
  mkdir -p "$(dirname "$dst")"
  curl -sfL "$base/$src" -o "$dst.part"
  actual=$(sha256 "$dst.part")
  if [[ "$actual" != "$expected" ]]; then
    rm -f "$dst.part"
    echo "checksum mismatch for $src: expected $expected, got $actual" >&2
    exit 1
  fi
  mv "$dst.part" "$dst"
}

gst=100-gumbel_social_transformer-faster_lstm-lr_0.001-init_temp_0.5-edge_head_0-ebd_64-snl_1-snh_8-seed_1000

# GST predictor trained on crowds with randomized human attributes (the default)
fetch "gst_updated/results/${gst}_rand/sj/checkpoint/args.pickle" \
  "gst_predictor/${gst}_rand/sj/checkpoint/args.pickle" \
  bd979d84b241dbb4db1f3e0b8457940ea7cd92fc1369e1f42ccabc22bb35ff1e
fetch "gst_updated/results/${gst}_rand/sj/checkpoint/epoch_100.pt" \
  "gst_predictor/${gst}_rand/sj/checkpoint/epoch_100.pt" \
  0f176bd724fdd3b16faeff02efdba43321e3a00719b277f05683711ad42657f2
# GST predictor trained without attribute randomization
fetch "gst_updated/results/$gst/sj/checkpoint/args.pickle" \
  "gst_predictor/$gst/sj/checkpoint/args.pickle" \
  a6f1a9b25b3eb0346d2993e456cc7d198607fadd9863c2c8405084d87f6377e0
fetch "gst_updated/results/$gst/sj/checkpoint/epoch_100.pt" \
  "gst_predictor/$gst/sj/checkpoint/epoch_100.pt" \
  177b45cf913b55f1f30f75d3eb743722fc3dc653337225191d4e567ab90b444a

# CrowdNav++ (attn_gst_rl) policy trained with the randomized GST predictor
fetch "trained_models/GST_predictor_rand/checkpoints/41665.pt" \
  "attn_gst_rl/GST_predictor_rand/checkpoints/41665.pt" \
  a60bdd3b8ca84457497365133b9055c80d55b11c5a3bc76b28e38d4200cfd8ce
fetch "trained_models/GST_predictor_rand/test/test_41665.pt.log" \
  "attn_gst_rl/GST_predictor_rand/test/test_41665.pt.log" \
  e2ff07d1de448438c30774346d07a3c5b01d899d20297d823204717fde758355

echo "pretrained models downloaded to $dest"
