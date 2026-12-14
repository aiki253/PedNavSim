"""Train a robot policy: dispatches to the trainer of the method named in cfg.robot.

Examples:
  uv run python -m crowdnav.train robot=attn_gst_rl robot.checkpoint=null
  uv run python -m crowdnav.train robot=attn_gst_rl_no_pred robot.checkpoint=null train.num_processes=8
  uv run python -m crowdnav.train robot=sarl train=sarl sim.human_num=5
"""

import logging

import hydra
from omegaconf import OmegaConf

from crowdnav.robot.attn_gst_rl.train import train as train_attn_gst_rl
from crowdnav.robot.sarl.train import train as train_sarl

log = logging.getLogger(__name__)

# config name (robot.name) -> train function. Add new trainable methods here.
TRAINERS = {
    "attn_gst_rl": train_attn_gst_rl,
    "sarl": train_sarl,
}


@hydra.main(config_path="../configs", config_name="config", version_base=None)
def main(cfg):
    out_dir = hydra.core.hydra_config.HydraConfig.get().runtime.output_dir
    log.info("config:\n" + OmegaConf.to_yaml(cfg, resolve=True))

    name = cfg.robot.name
    if name not in TRAINERS:
        raise ValueError(f"robot policy '{name}' has no trainer (known: {sorted(TRAINERS)})")
    TRAINERS[name](cfg, out_dir)


if __name__ == "__main__":
    main()
