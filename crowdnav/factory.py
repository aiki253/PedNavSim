"""Build the env config and robot policy from a composed Hydra config."""

from omegaconf import OmegaConf

from crowdnav.envs import CrowdEnv
from crowdnav.robot import ROBOT_POLICIES


def make_env_config(cfg):
    """Assemble the flat env config that CrowdEnv expects from the Hydra groups
    (the robot group carries its body and observation requirements)."""
    sim = OmegaConf.to_container(cfg.sim, resolve=True)
    humans = sim.pop("humans")
    return OmegaConf.create(
        {
            "sim": sim,
            "humans": humans,
            "robot": OmegaConf.to_container(cfg.robot.body, resolve=True),
            "pedestrian": OmegaConf.to_container(cfg.pedestrian, resolve=True),
            "reward": OmegaConf.to_container(cfg.reward, resolve=True),
            "obs": OmegaConf.to_container(cfg.robot.obs, resolve=True),
            "render": OmegaConf.to_container(cfg.render, resolve=True)
            if "render" in cfg
            else {},
        }
    )


def make_env(cfg, render_mode=None, render_axis=None):
    return CrowdEnv(make_env_config(cfg), render_mode=render_mode, render_axis=render_axis)


def make_robot_policy(cfg, env):
    """Instantiate the robot policy named in cfg.robot for single-env use."""
    name = cfg.robot.name
    time_step = cfg.sim.time_step

    if name == "attn_gst_rl":
        return ROBOT_POLICIES["attn_gst_rl"](
            time_step=time_step,
            network_args=cfg.robot.network,
            obs_space=env.observation_space,
            action_space=env.action_space,
            base=cfg.robot.base,
            checkpoint_path=cfg.robot.checkpoint,
            obs_type=cfg.robot.obs.type,
            device=cfg.device,
            gst_model_dir=cfg.robot.get("gst_model_dir"),
            pred_interval=int(cfg.sim.pred_timestep // cfg.sim.time_step),
            predict_steps=cfg.sim.predict_steps,
        )

    if name == "sarl":
        return ROBOT_POLICIES["sarl"](
            time_step=time_step,
            network=OmegaConf.to_container(cfg.robot.network, resolve=True),
            reward=OmegaConf.to_container(cfg.reward, resolve=True),
            gamma=cfg.robot.gamma,
            kinematics=cfg.robot.body.kinematics,
            speed_samples=cfg.robot.speed_samples,
            rotation_samples=cfg.robot.rotation_samples,
            checkpoint=cfg.robot.checkpoint,
            device=cfg.device,
        )

    params = OmegaConf.to_container(cfg.robot.get("params") or {}, resolve=True)
    return ROBOT_POLICIES[name](time_step=time_step, **params)
