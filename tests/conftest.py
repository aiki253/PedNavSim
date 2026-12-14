import numpy as np
import pytest
from omegaconf import OmegaConf


@pytest.fixture
def env_config():
    return OmegaConf.create(
        {
            "sim": {
                "scenario": "circle_crossing",
                "time_limit": 50, "time_step": 0.25, "human_num": 5, "human_num_range": 0,
                "circle_radius": float(6 * np.sqrt(2)), "arena_size": 6, "predict_steps": 5,
                "pred_timestep": 0.25, "predict_method": "truth", "randomize_attributes": False,
                "val_size": 100, "test_size": 500, "run_until_humans_done": False,
            },
            "robot": {
                "radius": 0.3, "v_pref": 1, "visible": False, "fov": 2.0,
                "sensor_range": 5, "kinematics": "holonomic",
            },
            "humans": {
                "radius": 0.3, "v_pref": 1, "visible": True, "fov": 2.0,
                "random_goal_changing": True, "goal_change_chance": 0.5,
                "end_goal_changing": True, "end_goal_change_chance": 1.0,
            },
            "pedestrian": {
                "name": "orca",
                "params": {
                    "neighbor_dist": 10, "safety_space": 0.15,
                    "time_horizon": 5, "time_horizon_obst": 5,
                },
            },
            "reward": {
                "success_reward": 10, "collision_penalty": -20, "discomfort_dist": 0.25,
                "discomfort_penalty_factor": 10, "danger_zone": "future",
                "use_pred_penalty": False,
            },
            "obs": {"type": "graph", "sort_humans": True},
        }
    )
