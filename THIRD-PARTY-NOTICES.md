# Third-party notices

This repository contains code ported or derived from the following MIT-licensed
projects. Per the MIT license, their copyright notices are reproduced here; the
license text (identical for all entries) is included once at the bottom.

## CrowdNav_Prediction_AttnGraph

- Copyright (c) 2023 Shuijing Liu
- https://github.com/Shuijing725/CrowdNav_Prediction_AttnGraph
- This repository started as a modernized rebuild of it (simulator, observation
  formats, attn_gst_rl method, GST predictor); its notice is also carried in the
  top-level LICENSE. `scripts/download_models.sh` downloads its pretrained GST
  predictor and CrowdNav++ policy weights (not redistributed in this repository).

## CrowdNav (original SARL implementation)

- Copyright (c) 2018 VITA lab at EPFL
- https://github.com/vita-epfl/CrowdNav
- `crowdnav/robot/sarl/`: the SARL method (value network, CADRL/MultiHumanRL/SARL
  policy stack, imitation-learning + deep V-learning trainer) is ported from
  `crowd_nav/` (C. Chen, Y. Liu, S. Kreiss, A. Alahi, "Crowd-Robot Interaction:
  Crowd-aware Robot Navigation with Attention-based Deep Reinforcement Learning,"
  ICRA 2019).

## HiCrowd

- Copyright (c) 2026 PL
- https://github.com/test-bai-cpu/HiCrowd
- `crowdnav/envs/scenarios/dataset_playback.py`: the ETH/UCY trajectory loading
  (parsing, interpolation, fps resampling, frame indexing) is a near-verbatim port
  of `sim/data_loader.py`.

## dataset-crowd-simulation

- Copyright (c) 2025 Allan Wang
- https://github.com/allanwangliqian/dataset-crowd-simulation
- The original source of HiCrowd's data loader, and of the episode case-generation
  procedure (focus regions, robot start/goal tasks) ported into
  `crowdnav/envs/scenarios/dataset_playback.py` from `test_case_generation.py`.

## mppi_playground

- Copyright (c) 2023 kohonda
- https://github.com/kohonda/mppi_playground
- `crowdnav/robot/mppi/solver.py`: the generic MPPI solver is derived from it
  (used by both the `mppi` and `gst_mppi` robot policies).

# Datasets (not covered by the MIT license)

The ETH and UCY pedestrian trajectory annotations downloaded by
`scripts/download_eth_ucy.sh` (mirrored by the MIT-licensed
[OpenTraj](https://github.com/crowdbotp/OpenTraj) repository) are third-party
research data owned by their original institutions and are intended for academic
use with citation:

- ETH (BIWI walking pedestrians): S. Pellegrini, A. Ess, K. Schindler, L. van Gool,
  "You'll Never Walk Alone: Modeling Social Behavior for Multi-target Tracking,"
  ICCV 2009.
- UCY (Crowds-by-Example): A. Lerner, Y. Chrysanthou, D. Lischinski,
  "Crowds by Example," Computer Graphics Forum, 2007.

The MADRAS dense-crowd trajectories downloaded by `scripts/download_madras.sh`
(Zenodo, https://doi.org/10.5281/zenodo.13830435) are distributed under
CC-BY 4.0; cite:

- O. Dufour, H.-T. Dang, J. Cordes, R. Korbmacher, M. Chraibi, B. Gaudou,
  A. Nicolas, A. Tordeux, "Dense Crowd Dynamics and Pedestrian Trajectories:
  A Multiscale Field Dataset from the Festival of Lights in Lyon,"
  Scientific Data 12, 718 (2025).

# MIT License

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
