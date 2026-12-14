"""Unified crowd navigation environment.

Replaces the old CrowdSim / CrowdSimVarNum / CrowdSimPred / CrowdSimPredRealGST class
hierarchy with one gymnasium env whose behavior is composed from a scenario, an
observation builder, and a reward function, all selected in the config.

The robot is only a body here: its actions always come from outside (an RL agent, MPC,
or a reactive policy driven by the evaluation loop). Pedestrians are simulated inside
the env by their attached PedestrianPolicy.
"""

import copy

import gymnasium as gym
import numpy as np
from numpy.linalg import norm

from crowdnav.envs.core.actions import ActionRot, ActionXY
from crowdnav.envs.core.agent import Human, Robot
from crowdnav.envs.core.info import Timeout
from crowdnav.envs.core.states import JointState
from crowdnav.envs.core.walls import as_wall_array, resolve_wall_contact
from crowdnav.envs.observations import OBSERVATION_BUILDERS
from crowdnav.envs.rewards import RewardFunction
from crowdnav.envs.scenarios import SCENARIOS
from crowdnav.envs.visibility import detect_visible
from crowdnav.pedestrian import PEDESTRIAN_POLICIES


class CrowdEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"]}

    def __init__(self, config, render_mode=None, render_axis=None):
        """config: nested config (OmegaConf DictConfig or any attribute-accessible object)
        with groups sim, robot, humans, pedestrian, reward, obs. See configs/."""
        self.config = config
        self.render_mode = render_mode
        self.render_axis = render_axis

        sim = config.sim
        self.time_limit = sim.time_limit
        self.time_step = sim.time_step
        self.randomize_attributes = sim.randomize_attributes
        self.base_human_num = sim.human_num
        self.human_num_range = sim.human_num_range
        assert self.base_human_num > self.human_num_range
        self.max_human_num = sim.human_num + sim.human_num_range
        self.min_human_num = sim.human_num - sim.human_num_range
        self.predict_steps = sim.predict_steps
        self.predict_method = sim.predict_method
        # prediction period / control period
        self.pred_interval = int(sim.pred_timestep // sim.time_step)
        self.buffer_len = self.predict_steps * self.pred_interval

        self.human_radius = config.humans.radius

        # crowd-showcase mode: a human that reaches its goal leaves the scene, the
        # episode ends when the whole crowd has left (or at time_limit), and robot
        # events do not end it
        self.run_until_humans_done = sim.run_until_humans_done
        if self.run_until_humans_done and (
            config.humans.random_goal_changing or config.humans.end_goal_changing
        ):
            raise ValueError(
                "sim.run_until_humans_done requires sim.humans.random_goal_changing=false "
                "and sim.humans.end_goal_changing=false, otherwise humans re-target "
                "forever and the episode can never finish"
            )

        # episode-case bookkeeping (identical to the original seeding scheme so test
        # cases stay reproducible)
        self.case_capacity = {"train": np.iinfo(np.uint32).max - 2000, "val": 1000, "test": 1000}
        self.case_size = {
            "train": np.iinfo(np.uint32).max - 2000,
            "val": sim.val_size,
            "test": sim.test_size,
        }
        self.case_counter = {"train": 0, "test": 0, "val": 0}
        self.phase = "train"
        self.test_case = None
        self.this_seed = 0  # base seed, set per parallel env by the vec-env factory
        self.nenv = 1

        self.scenario = SCENARIOS[sim.scenario].build(config)
        # static walls (num_walls, 4) of scenarios that define them: physical obstacles
        # for the pedestrians (avoided by their policies, enforced in step()) and for
        # the robot (touching one ends the episode as a collision)
        self.walls = as_wall_array(getattr(self.scenario, "walls", ()))
        if self.run_until_humans_done and self.scenario.manages_population:
            raise ValueError(
                "sim.run_until_humans_done is undefined for population-managing "
                "scenarios (dataset playback): recorded pedestrians enter and leave "
                "continuously and have no goals to reach"
            )

        self.reward_fn = RewardFunction(
            success_reward=config.reward.success_reward,
            collision_penalty=config.reward.collision_penalty,
            discomfort_dist=config.reward.discomfort_dist,
            discomfort_penalty_factor=config.reward.discomfort_penalty_factor,
            danger_zone=config.reward.danger_zone,
            use_pred_penalty=config.reward.use_pred_penalty,
        )

        self.obs_builder = OBSERVATION_BUILDERS[config.obs.type](
            max_human_num=self.max_human_num,
            predict_steps=self.predict_steps,
            sort_humans=config.obs.sort_humans,
            num_walls=len(self.walls),
        )
        self.observation_space = self.obs_builder.space()
        self.action_space = gym.spaces.Box(-np.inf, np.inf, shape=(2,), dtype=np.float32)

        self.robot = Robot(
            radius=config.robot.radius,
            v_pref=config.robot.v_pref,
            visible=config.robot.visible,
            fov=config.robot.fov,
            kinematics=config.robot.kinematics,
            time_step=self.time_step,
            sensor_range=config.robot.sensor_range,
        )

        # episode state
        self.humans: list[Human] = []
        self.human_num = self.base_human_num
        self.global_time = 0.0
        self.step_counter = 0
        self.id_counter = 0
        self.rand_seed = None
        self.potential = None
        self.desired_velocity = [0.0, 0.0]
        self.last_human_states = np.zeros((self.human_num, 5))
        self.prev_human_pos = np.zeros((self.human_num, 5))
        self.human_visibility = [False] * self.human_num
        self.observed_human_ids = []
        self.human_future_traj = None
        self.gst_out_traj = None  # external predictions, for rendering only
        self.render_data = None  # policy-supplied overlays (MPPI plans/samples), rendering only

        # observable state of an out-of-view agent (parked far away)
        self._dummy_human_obs = None  # built lazily; radius may be randomized

    # ------------------------------------------------------------------
    # agent construction
    # ------------------------------------------------------------------

    def _make_pedestrian_policy(self):
        name = self.config.pedestrian.name
        params = dict(self.config.pedestrian.params)
        # the original code randomizes ORCA's neighbor_dist per human
        if self.randomize_attributes and name == "orca":
            params["neighbor_dist"] = np.random.uniform(5, 10)
        policy = PEDESTRIAN_POLICIES[name](time_step=self.time_step, **params)
        if len(self.walls):
            policy.set_walls(self.walls)
        return policy

    def _make_human(self):
        cfg = self.config.humans
        return Human(
            radius=cfg.radius,
            v_pref=cfg.v_pref,
            visible=cfg.visible,
            fov=cfg.fov,
            time_step=self.time_step,
            policy=self._make_pedestrian_policy(),
        )

    def _spawn_new_human(self, human_id):
        human = self.scenario.spawn_human(self._make_human(), self.robot, self.humans)
        human.id = human_id
        return human

    # ------------------------------------------------------------------
    # gymnasium API
    # ------------------------------------------------------------------

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        phase = self.phase
        assert phase in ["train", "val", "test"]
        if self.test_case is not None:
            self.case_counter[phase] = self.test_case

        self.global_time = 0.0
        self.step_counter = 0
        self.id_counter = 0
        self.humans = []
        self.observed_human_ids = []
        self.desired_velocity = [0.0, 0.0]
        self.gst_out_traj = None
        self.render_data = None

        # deterministic per-case seed: val cases start at 0, test at 1000, train at 2000
        counter_offset = {
            "train": self.case_capacity["val"] + self.case_capacity["test"],
            "val": 0,
            "test": self.case_capacity["val"],
        }
        self.rand_seed = counter_offset[phase] + self.case_counter[phase] + self.this_seed
        np.random.seed(self.rand_seed)

        # spawn robot and humans
        self.scenario.spawn_robot(self.robot)
        if self.scenario.manages_population:
            self.humans = self.scenario.spawn_initial_humans(self)
            self.human_num = len(self.humans)
        else:
            if self.robot.kinematics == "unicycle":
                self.human_num = np.random.randint(
                    1, self.base_human_num + self.human_num_range + 1
                )
            else:
                self.human_num = np.random.randint(
                    low=self.base_human_num - self.human_num_range,
                    high=self.base_human_num + self.human_num_range + 1,
                )
            for i in range(self.human_num):
                self.humans.append(self._spawn_new_human(human_id=i))

        self.last_human_states = np.zeros((self.human_num, 5))
        self.case_counter[phase] = (self.case_counter[phase] + int(1 * self.nenv)) % self.case_size[phase]

        # initialize the potential (distance-to-goal) for the progress reward
        rob_goal_vec = np.array([self.robot.gx, self.robot.gy]) - np.array([self.robot.px, self.robot.py])
        self.potential = -abs(np.linalg.norm(rob_goal_vec))

        ob = self._generate_ob(reset=True)
        return ob, {}

    def step(self, action):
        action = self._process_action(action)

        human_actions = self._get_human_actions()

        # ground-truth future trajectories are needed in testing for the intrusion metrics
        # and the 'future' danger zone
        if self.phase == "test":
            self.calc_human_future_traj(method="truth")

        reward, done, episode_info = self.reward_fn.compute(self, action)

        # advance the world
        self.robot.step(action)
        for i, human_action in enumerate(human_actions):
            self._step_human(self.humans[i], human_action)
        self.global_time += self.time_step
        self.step_counter += 1

        info = {"info": episode_info}

        self._add_remove_humans()
        if self.run_until_humans_done:
            self._remove_arrived_humans()

        ob = self._generate_ob(reset=False)

        self._update_human_goals()

        terminated = done and not isinstance(episode_info, Timeout)
        truncated = done and isinstance(episode_info, Timeout)
        if self.run_until_humans_done:
            # arrived humans have already left the scene (_remove_arrived_humans);
            # static humans can never arrive and don't keep the episode alive
            terminated = all(
                human.is_obstacle or human.v_pref == 0 for human in self.humans
            )
            truncated = not terminated and self.global_time >= self.time_limit
        return ob, reward, terminated, truncated, info

    def _step_human(self, human, action):
        """Advance one human; walls are physical, so a move into a wall is cut short at
        the wall (the human slides along it) and its velocity is the realized one."""
        start = human.position
        human.step(action)
        if len(self.walls) == 0:
            return
        px, py = resolve_wall_contact(self.walls, start, human.position, human.radius)
        if (px, py) != human.position:
            human.px, human.py = px, py
            human.vx = (px - start[0]) / self.time_step
            human.vy = (py - start[1]) / self.time_step

    def render(self):
        if self.render_mode is None:
            return None
        from crowdnav.envs.rendering import render_frame

        # "human" shows the frame in the interactive window; "rgb_array" draws
        # headlessly and returns the frame as an (H, W, 4) uint8 array
        return render_frame(self, self.render_axis, interactive=self.render_mode == "human")

    # ------------------------------------------------------------------
    # robot action handling
    # ------------------------------------------------------------------

    def _process_action(self, action):
        """Convert a raw policy output into a clipped ActionXY/ActionRot."""
        if isinstance(action, (ActionXY, ActionRot)):
            return action

        raw = np.asarray(action, dtype=np.float64).flatten()
        if self.robot.kinematics == "holonomic":
            speed = np.linalg.norm(raw)
            if speed > self.robot.v_pref:
                raw = raw / speed * self.robot.v_pref
            return ActionXY(raw[0], raw[1])
        else:
            # clip changes of v and theta (limits chosen for the Turtlebot2i in the
            # original sim2real work; the trained unicycle models assume them)
            v_delta = np.clip(raw[0], -0.1, 0.087)
            r_delta = np.clip(raw[1], -0.06, 0.06)
            # the network outputs delta v: integrate it into the desired velocity
            self.desired_velocity[0] = np.clip(
                self.desired_velocity[0] + v_delta, -self.robot.v_pref, self.robot.v_pref
            )
            return ActionRot(self.desired_velocity[0], r_delta)

    # ------------------------------------------------------------------
    # pedestrian simulation
    # ------------------------------------------------------------------

    def _dummy_obs(self, radius):
        from crowdnav.envs.core.states import ObservableState

        return ObservableState(7, 7, 0, 0, radius)

    def _get_human_actions(self):
        """Ask every human's policy for its next action."""
        human_actions = []
        dummy_human = self._dummy_obs(self.config.humans.radius)
        dummy_robot = self._dummy_obs(self.robot.radius)

        for human in self.humans:
            ob = []
            for other in self.humans:
                if other is human:
                    continue
                if self._agent_sees(human, other):
                    ob.append(other.get_observable_state())
                else:
                    ob.append(dummy_human)

            if self.robot.visible:
                if self._agent_sees(human, self.robot):
                    ob.append(self.robot.get_observable_state())
                else:
                    ob.append(dummy_robot)

            human_actions.append(human.act(ob))
        return human_actions

    def _agent_sees(self, human, other):
        return detect_visible(human, other, fov=human.fov, holonomic_heading=True)

    def _robot_sees(self, human):
        return detect_visible(
            self.robot, human,
            fov=self.robot.fov,
            sensor_range=self.robot.sensor_range,
            holonomic_heading=self.robot.kinematics == "holonomic",
        )

    def _update_visibility(self):
        self.human_visibility = [self._robot_sees(h) for h in self.humans]
        self.observed_human_ids = np.where(self.human_visibility)[0]
        return int(np.sum(self.human_visibility))

    def update_last_human_states(self, reset):
        """Update the robot's belief of human states: visible humans are updated with
        ground truth, invisible ones are extrapolated linearly."""
        for i in range(self.human_num):
            if self.human_visibility[i]:
                self.last_human_states[i, :] = np.array(self.humans[i].get_observable_state())
            elif reset:
                self.last_human_states[i, :] = np.array([15.0, 15.0, 0.0, 0.0, 0.3])
            else:
                px, py, vx, vy, r = self.last_human_states[i, :]
                self.last_human_states[i, :] = np.array(
                    [px + vx * self.time_step, py + vy * self.time_step, vx, vy, r]
                )

    def calc_human_future_traj(self, method):
        """Compute future trajectories of all humans: 'truth' rolls the pedestrian
        policies forward, 'const_vel' extrapolates. Returns [predict_steps+1, human_num, 4]."""
        # a visible robot influences human motion, so include it in the rollout
        human_num = self.human_num + 1 if self.robot.visible else self.human_num
        if method == "truth":
            self.human_future_traj = np.zeros((self.buffer_len + 1, human_num, 4))
        elif method == "const_vel":
            self.human_future_traj = np.zeros((self.predict_steps + 1, human_num, 4))
        else:
            raise NotImplementedError(f"unknown prediction method: {method}")

        for i in range(self.human_num):
            self.human_future_traj[0, i] = np.array(self.humans[i].get_observable_state())[:-1]

        if method == "const_vel":
            # use displacement-based velocity for fairness with learned predictors
            self.human_future_traj[0, :, 2:4] = self.prev_human_pos[:, 2:4]

        if self.robot.visible:
            self.human_future_traj[0, -1] = np.array(self.robot.get_observable_state())[:-1]

        if method == "truth":
            for i in range(1, self.buffer_len + 1):
                for j in range(self.human_num):
                    policy = self.humans[j].policy
                    if hasattr(policy, "predict_future"):
                        # playback pedestrians: the true future is the recording itself
                        action = ActionXY(
                            *policy.predict_future(self.human_future_traj[i - 1, j, :2], i - 1)
                        )
                    else:
                        full_state = np.concatenate(
                            (self.human_future_traj[i - 1, j],
                             np.array(self.humans[j].get_full_state())[4:])
                        )
                        observable_states = []
                        for k in range(self.human_num):
                            if j == k:
                                continue
                            observable_states.append(
                                np.concatenate((self.human_future_traj[i - 1, k], [self.humans[k].radius]))
                            )
                        action = self.humans[j].act_joint_state(JointState(full_state, observable_states))
                    self.human_future_traj[i, j] = self.humans[j].one_step_lookahead(
                        self.human_future_traj[i - 1, j, :2], action
                    )

                if self.robot.visible:
                    action = ActionXY(*self.human_future_traj[i - 1, -1, 2:])
                    self.human_future_traj[i, -1] = self.robot.one_step_lookahead(
                        self.human_future_traj[i - 1, -1, :2], action
                    )
            # subsample to the prediction interval
            self.human_future_traj = self.human_future_traj[:: self.pred_interval]
        else:  # const_vel
            self.human_future_traj = np.tile(
                self.human_future_traj[0].reshape(1, human_num, 4),
                (self.predict_steps + 1, 1, 1),
            )
            pred_timestep = np.tile(
                np.arange(0, self.predict_steps + 1, dtype=float).reshape((-1, 1, 1))
                * self.time_step * self.pred_interval,
                [1, human_num, 2],
            )
            self.human_future_traj[:, :, :2] += pred_timestep * self.human_future_traj[:, :, 2:]

        if self.robot.visible:
            self.human_future_traj = self.human_future_traj[:, :-1]

        # park invisible humans far away
        invisible = np.logical_not(self.human_visibility)
        self.human_future_traj[:, invisible, :2] = 15
        self.human_future_traj[:, invisible, 2:] = 0
        return self.human_future_traj

    # ------------------------------------------------------------------
    # per-step world dynamics
    # ------------------------------------------------------------------

    def _generate_ob(self, reset):
        self._update_visibility()
        self.prev_human_pos = copy.deepcopy(self.last_human_states)
        self.update_last_human_states(reset=reset)
        return self.obs_builder.build(self, reset)

    def _add_remove_humans(self):
        """Update the crowd population: a population-managing scenario (dataset playback)
        syncs it to the recording; otherwise humans are randomly added/removed every
        5 seconds (only if human_num_range > 0)."""
        if self.scenario.manages_population:
            self.scenario.sync_population(self)
            return

        if self.human_num_range == 0 or self.global_time % 5 != 0:
            return

        if np.random.rand() < 0.5:
            # removing humans behind the highest observed id keeps belief rows consistent
            if len(self.observed_human_ids) == 0:
                max_remove_num = self.human_num - self.min_human_num
            else:
                max_remove_num = min(
                    self.human_num - self.min_human_num,
                    (self.human_num - 1) - max(self.observed_human_ids),
                )
            remove_num = np.random.randint(low=0, high=max_remove_num + 1)
            for _ in range(remove_num):
                self.humans.pop()
            self.human_num -= remove_num
            self.last_human_states = self.last_human_states[: self.human_num]
        else:
            add_num = np.random.randint(low=0, high=self.human_num_range + 1)
            if add_num > 0:
                true_add_num = 0
                for i in range(self.human_num, self.human_num + add_num):
                    if i == self.max_human_num:
                        break
                    self.humans.append(self._spawn_new_human(human_id=i))
                    true_add_num += 1
                self.human_num += true_add_num
                if true_add_num > 0:
                    self.last_human_states = np.concatenate(
                        (self.last_human_states, np.array([[15, 15, 0, 0, 0.3]] * true_add_num)),
                        axis=0,
                    )

        assert self.min_human_num <= self.human_num <= self.max_human_num

    def _remove_arrived_humans(self):
        """Crowd-showcase mode (run_until_humans_done): a human that reached its
        goal leaves the scene (same bookkeeping as the playback population sync)."""
        keep = [
            k
            for k, human in enumerate(self.humans)
            if human.is_obstacle
            or human.v_pref == 0
            or norm((human.gx - human.px, human.gy - human.py)) >= human.radius
        ]
        if len(keep) < len(self.humans):
            self.humans = [self.humans[k] for k in keep]
            self.last_human_states = self.last_human_states[keep]
            self.human_num = len(self.humans)

    def _update_human_goals(self):
        # a population-managing scenario fixes each human's goal to its recorded track
        if self.scenario.manages_population:
            return

        humans_cfg = self.config.humans

        # all humans may change goals midway every 5 seconds
        if humans_cfg.random_goal_changing and self.global_time % 5 == 0:
            for human in self.humans:
                if human.is_obstacle or human.v_pref == 0:
                    continue
                if np.random.random() <= humans_cfg.goal_change_chance:
                    self.scenario.update_human_goal(human, self.robot, self.humans)

        # a human that reached its goal gets a new one (or is respawned)
        if humans_cfg.end_goal_changing:
            for i, human in enumerate(self.humans):
                if norm((human.gx - human.px, human.gy - human.py)) < human.radius:
                    if self.robot.kinematics == "holonomic":
                        self.humans[i] = self._spawn_new_human(human_id=i)
                    else:
                        self.scenario.update_human_goal(human, self.robot, self.humans)

    # ------------------------------------------------------------------
    # external predictions (GST wrapper)
    # ------------------------------------------------------------------

    def set_gst_predictions(self, data):
        """Receive predicted trajectories from the GST vector-env wrapper (for rendering)."""
        self.gst_out_traj = data
        return True

    def set_render_data(self, data):
        """Receive policy-side visualization overlays (see rendering.render_frame)."""
        self.render_data = data
        return True
