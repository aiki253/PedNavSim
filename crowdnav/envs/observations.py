"""Observation builders.

Each builder turns the simulator's internal state into one observation format and
declares the matching gymnasium space. Which builder to use is selected in the config
(usually dictated by the robot policy: graph formats for the attention networks,
'state' for reactive / optimization-based policies such as ORCA or MPC).
"""


import gymnasium as gym
import numpy as np


class ObservationBuilder:
    def __init__(self, max_human_num, predict_steps, sort_humans=True, num_walls=0):
        self.max_human_num = max_human_num
        self.predict_steps = predict_steps
        self.sort_humans = sort_humans
        # static walls of the scenario; only the 'state' format reports them
        self.num_walls = num_walls

    def space(self) -> gym.spaces.Space:
        raise NotImplementedError

    def build(self, env, reset: bool) -> dict:
        """Compute the observation. Called by the env after its belief state is updated."""
        raise NotImplementedError


class GraphObsBase(ObservationBuilder):
    """Shared robot_node / temporal_edges parts of the graph observation formats."""

    def _robot_parts(self, env):
        robot = env.robot
        # px, py, r, gx, gy, v_pref, theta (no velocity)
        robot_node = np.array(
            [[robot.px, robot.py, robot.radius, robot.gx, robot.gy, robot.v_pref, robot.theta]],
            dtype=np.float32,
        )
        temporal_edges = np.array([[robot.vx, robot.vy]], dtype=np.float32)
        return robot_node, temporal_edges

    def _base_spaces(self):
        return {
            "robot_node": gym.spaces.Box(-np.inf, np.inf, shape=(1, 7), dtype=np.float32),
            "temporal_edges": gym.spaces.Box(-np.inf, np.inf, shape=(1, 2), dtype=np.float32),
            "detected_human_num": gym.spaces.Box(-np.inf, np.inf, shape=(1,), dtype=np.float32),
            "visible_masks": gym.spaces.MultiBinary(self.max_human_num),
        }


class GraphObs(GraphObsBase):
    """No-prediction format (ported from CrowdSimVarNum.generate_ob):
    spatial_edges holds each human's position relative to the robot."""

    def space(self):
        spaces = self._base_spaces()
        spaces["spatial_edges"] = gym.spaces.Box(
            -np.inf, np.inf, shape=(self.max_human_num, 2), dtype=np.float32
        )
        return gym.spaces.Dict(spaces)

    def build(self, env, reset):
        robot_node, temporal_edges = self._robot_parts(env)
        num_visibles = int(np.sum(env.human_visibility))

        all_spatial_edges = np.ones((self.max_human_num, 2)) * np.inf
        for i in range(env.human_num):
            if env.human_visibility[i]:
                all_spatial_edges[env.humans[i].id, :2] = (
                    env.last_human_states[i, :2] - np.array([env.robot.px, env.robot.py])
                )

        visible_masks = np.zeros(self.max_human_num, dtype=np.int8)
        if self.sort_humans:
            spatial_edges = np.array(sorted(all_spatial_edges, key=np.linalg.norm))
            visible_masks[:num_visibles] = 1
        else:
            spatial_edges = all_spatial_edges
            visible_masks[: env.human_num] = env.human_visibility
        spatial_edges[np.isinf(spatial_edges)] = 15

        return {
            "robot_node": robot_node,
            "temporal_edges": temporal_edges,
            "spatial_edges": spatial_edges.astype(np.float32),
            "visible_masks": visible_masks,
            # dummy human when nothing is detected so pack_padded_sequence works downstream
            "detected_human_num": np.array([max(num_visibles, 1)], dtype=np.float32),
        }


class PredGraphObs(GraphObsBase):
    """Prediction format (ported from CrowdSimPred.generate_ob): spatial_edges holds each
    human's current + predicted future positions relative to the robot, computed inside
    the sim with the ground-truth or constant-velocity predictor."""

    def space(self):
        spaces = self._base_spaces()
        spaces["spatial_edges"] = gym.spaces.Box(
            -np.inf, np.inf,
            shape=(self.max_human_num, 2 * (self.predict_steps + 1)),
            dtype=np.float32,
        )
        return gym.spaces.Dict(spaces)

    def build(self, env, reset):
        robot_node, temporal_edges = self._robot_parts(env)
        num_visibles = int(np.sum(env.human_visibility))

        edge_dim = 2 * (self.predict_steps + 1)
        spatial_edges = np.ones((self.max_human_num, edge_dim)) * np.inf

        # [pred_steps + 1, human_num, 4] -> [human_num, (pred_steps+1)*2] relative positions
        predicted_states = env.calc_human_future_traj(method=env.predict_method)
        predicted_pos = np.transpose(predicted_states[:, :, :2], (1, 0, 2)) - np.array(
            [env.robot.px, env.robot.py]
        )
        vis = np.asarray(env.human_visibility, dtype=bool)
        if env.human_num > 0:  # reshape(n, -1) is undefined for n == 0 (dataset playback)
            spatial_edges[: env.human_num][vis] = predicted_pos.reshape((env.human_num, -1))[vis]

        visible_masks = np.zeros(self.max_human_num, dtype=np.int8)
        if self.sort_humans:
            spatial_edges = np.array(sorted(spatial_edges, key=lambda x: np.linalg.norm(x[:2])))
            visible_masks[:num_visibles] = 1
        else:
            visible_masks[: env.human_num] = env.human_visibility
        spatial_edges[np.isinf(spatial_edges)] = 15

        return {
            "robot_node": robot_node,
            "temporal_edges": temporal_edges,
            "spatial_edges": spatial_edges.astype(np.float32),
            "visible_masks": visible_masks,
            "detected_human_num": np.array([max(num_visibles, 1)], dtype=np.float32),
        }


class GstGraphObs(GraphObsBase):
    """GST format (ported from CrowdSimPredRealGST.generate_ob): spatial_edges has the
    prediction layout, but filled with the tiled current positions as placeholders.
    A vector-env wrapper replaces them with the GST network's predictions; humans are
    never sorted here because the predictor needs stable IDs."""

    def space(self):
        spaces = self._base_spaces()
        spaces["spatial_edges"] = gym.spaces.Box(
            -np.inf, np.inf,
            shape=(self.max_human_num, 2 * (self.predict_steps + 1)),
            dtype=np.float32,
        )
        return gym.spaces.Dict(spaces)

    def build(self, env, reset):
        graph_builder = GraphObs(self.max_human_num, self.predict_steps, sort_humans=False)
        ob = graph_builder.build(env, reset)
        ob["spatial_edges"] = np.tile(ob["spatial_edges"], self.predict_steps + 1)
        return ob


class StateObs(ObservationBuilder):
    """Ground-truth style observation for reactive / optimization-based robot policies
    (ORCA, social force, MPC). Provides the robot's full state and the belief states of
    all humans; with a 360-degree FOV and unlimited sensor range the belief equals the
    ground truth. In a scenario with walls the observation also carries the static
    wall map under 'walls' (the key is absent when there are no walls)."""

    def space(self):
        spaces = self._base_spaces()
        if self.num_walls:
            # every wall segment of the scene: x0, y0, x1, y1
            spaces["walls"] = gym.spaces.Box(
                -np.inf, np.inf, shape=(self.num_walls, 4), dtype=np.float32
            )
        return gym.spaces.Dict(spaces)

    def _base_spaces(self):
        return (
            {
                # px, py, vx, vy, radius, gx, gy, v_pref, theta
                "robot_node": gym.spaces.Box(-np.inf, np.inf, shape=(9,), dtype=np.float32),
                # belief state of every human: px, py, vx, vy, radius
                "human_states": gym.spaces.Box(
                    -np.inf, np.inf, shape=(self.max_human_num, 5), dtype=np.float32
                ),
                "visible_masks": gym.spaces.MultiBinary(self.max_human_num),
                "detected_human_num": gym.spaces.Box(-np.inf, np.inf, shape=(1,), dtype=np.float32),
            }
        )

    def build(self, env, reset):
        ob = self._build_base(env)
        if self.num_walls:
            ob["walls"] = env.walls.astype(np.float32)
        return ob

    def _build_base(self, env):
        human_states = np.zeros((self.max_human_num, 5), dtype=np.float32)
        human_states[:, :2] = 15  # dummy far-away position for absent humans
        human_states[: env.human_num] = env.last_human_states

        visible_masks = np.zeros(self.max_human_num, dtype=np.int8)
        visible_masks[: env.human_num] = env.human_visibility

        return {
            "robot_node": np.array(env.robot.get_full_state(), dtype=np.float32),
            "human_states": human_states,
            "visible_masks": visible_masks,
            "detected_human_num": np.array(
                [max(int(np.sum(env.human_visibility)), 1)], dtype=np.float32
            ),
        }


# config name (obs.type) -> observation builder. Add new observation formats here.
OBSERVATION_BUILDERS = {
    "graph": GraphObs,
    "graph_pred": PredGraphObs,
    "graph_gst": GstGraphObs,
    "state": StateObs,
}
