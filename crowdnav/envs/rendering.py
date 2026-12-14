"""Matplotlib rendering of the environment (ported from the original render methods).

Display options come from the 'render' config group (configs/render/default.yaml);
policies can additionally publish overlays through env.render_data:
  robot_plan:            (horizon + 1, 2) optimal robot trajectory
  robot_samples:         (N, horizon + 1, 2) sampled robot trajectories
  robot_sample_weights:  (N,) importance weights of the samples
  human_pred:            (num_humans, horizon + 1, 2) predicted human trajectories
"""

import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patches

ROBOT_COLOR = "gold"
GOAL_COLOR = "red"
ARROW_COLOR = "red"
WALL_COLOR = "dimgray"
ARROW_STYLE = patches.ArrowStyle("->", head_length=4, head_width=2)
PRED_COLOR = "tab:orange"
PLAN_COLOR = "tab:green"
SAMPLE_COLOR = "tab:blue"


def _option(cfg, key, default):
    if cfg is None:
        return default
    value = cfg.get(key, default)
    return default if value is None else value


def _fov_line_endpoint(ang, point, extend_factor):
    fov_line_rot = np.array(
        [[np.cos(ang), -np.sin(ang), 0], [np.sin(ang), np.cos(ang), 0], [0, 0, 1]]
    )
    point.extend([1])
    new_point = np.matmul(fov_line_rot, np.reshape(point, [3, 1]))
    return [extend_factor * new_point[0, 0], extend_factor * new_point[1, 0], 1]


def _draw_traj(ax, artists, points, color, linewidth=1.5, alpha=0.8,
               linestyle="-", marker="o", markersize=3):
    line = mlines.Line2D(
        points[:, 0], points[:, 1], color=color, linewidth=linewidth, alpha=alpha,
        linestyle=linestyle, marker=marker, markersize=markersize,
    )
    ax.add_artist(line)
    artists.append(line)


def _draw_human_predictions(env, ax, artists, robot, style, alpha):
    """Externally supplied predictions (GST), stored relative to the robot."""
    for i in range(len(env.humans)):
        rel = np.asarray(env.gst_out_traj[i]).reshape(-1, 2)[: env.predict_steps]
        points = rel + np.array(robot.position)
        if style == "circles":
            for point in points:
                circle = plt.Circle(
                    point, env.human_radius, fill=False, color=PRED_COLOR,
                    linewidth=1.5, alpha=alpha,
                )
                ax.add_artist(circle)
                artists.append(circle)
        else:
            _draw_traj(ax, artists, points, PRED_COLOR, alpha=alpha)


def _draw_policy_overlays(env, ax, artists, mppi_cfg, pred_style, pred_alpha):
    """MPPI-family overlays published through env.render_data."""
    data = env.render_data

    samples = data.get("robot_samples")
    if samples is not None and len(samples):
        weights = data.get("robot_sample_weights")
        w = np.ones(len(samples)) if weights is None else np.asarray(weights)
        w = w / (w.max() + 1e-12)
        for traj, wi in zip(samples, w, strict=True):
            _draw_traj(ax, artists, np.asarray(traj), SAMPLE_COLOR,
                       linewidth=1.0, alpha=0.1 + 0.5 * float(wi), marker=None)

    if _option(mppi_cfg, "show_human_pred", True):
        human_pred = data.get("human_pred")
        if human_pred is not None:
            for traj in human_pred:
                if pred_style == "circles":
                    for point in np.asarray(traj)[1:]:
                        circle = plt.Circle(
                            point, env.human_radius, fill=False,
                            color=PRED_COLOR, linewidth=1.5, alpha=pred_alpha,
                        )
                        ax.add_artist(circle)
                        artists.append(circle)
                else:
                    _draw_traj(ax, artists, np.asarray(traj), PRED_COLOR, alpha=pred_alpha)

    if _option(mppi_cfg, "show_optimal_traj", True):
        plan = data.get("robot_plan")
        if plan is not None:
            _draw_traj(ax, artists, np.asarray(plan), PLAN_COLOR,
                       linewidth=2.0, alpha=0.9, markersize=3.5)


def render_frame(env, ax, pause=0.1, interactive=True):
    """Draw the current env state onto `ax`.

    interactive=True shows the frame in the open figure window (plt.pause);
    interactive=False draws onto the figure canvas without a GUI and returns
    the frame as an (H, W, 4) uint8 RGBA array (used for video recording).
    """
    if ax is None:
        raise ValueError(
            "render_axis is not set: create a matplotlib axis and pass it to CrowdEnv"
        )
    render_cfg = env.config.get("render", None)
    pred_style = _option(render_cfg, "prediction_style", "trajectory")
    pred_alpha = float(_option(render_cfg, "prediction_alpha", 0.35))
    # show_robot=false hides everything robot-related (body, goal, FOV, sensor
    # range) for crowd-only views; the sim itself is unchanged
    show_robot = bool(_option(render_cfg, "show_robot", True))

    artists = []
    robot = env.robot

    # static walls of scenarios that define them
    for x0, y0, x1, y1 in env.walls:
        wall = mlines.Line2D([x0, x1], [y0, y1], color=WALL_COLOR, linewidth=2.0)
        ax.add_artist(wall)
        artists.append(wall)

    if show_robot:
        goal = mlines.Line2D(
            [robot.gx], [robot.gy], color=GOAL_COLOR, marker="*", linestyle="None",
            markersize=15, label="Goal",
        )
        ax.add_artist(goal)
        artists.append(goal)

        robot_circle = plt.Circle(robot.position, robot.radius, fill=True, color=ROBOT_COLOR)
        ax.add_artist(robot_circle)
        artists.append(robot_circle)

    # heading arrows
    radius = robot.radius
    robot_theta = robot.heading()
    arrow_segments = []
    if show_robot:
        arrow_segments.append(
            (robot.position,
             (robot.px + radius * np.cos(robot_theta), robot.py + radius * np.sin(robot_theta)))
        )
    for human in env.humans:
        theta = np.arctan2(human.vy, human.vx)
        arrow_segments.append(
            ((human.px, human.py),
             (human.px + radius * np.cos(theta), human.py + radius * np.sin(theta)))
        )
    for segment in arrow_segments:
        arrow = patches.FancyArrowPatch(*segment, color=ARROW_COLOR, arrowstyle=ARROW_STYLE)
        ax.add_artist(arrow)
        artists.append(arrow)

    # robot field of view
    if show_robot and robot.fov < 2 * np.pi and _option(render_cfg, "show_fov_lines", True):
        fov_ang = robot.fov / 2
        end_dx = radius * np.cos(robot_theta)
        end_dy = radius * np.sin(robot_theta)
        for sign in (1, -1):
            endpoint = _fov_line_endpoint(sign * fov_ang, [end_dx, end_dy], 20.0 / robot.radius)
            line = mlines.Line2D(
                np.array([robot.px, robot.px + endpoint[0]]),
                np.array([robot.py, robot.py + endpoint[1]]),
                linestyle="--",
            )
            ax.add_artist(line)
            artists.append(line)

    # sensor range circle
    if show_robot and _option(render_cfg, "show_sensor_range", True):
        sensor_range = plt.Circle(
            robot.position, robot.sensor_range + robot.radius + env.human_radius,
            fill=False, linestyle="--",
        )
        ax.add_artist(sensor_range)
        artists.append(sensor_range)

    # humans: blue if visible to the robot, red otherwise (visibility is
    # robot-relative, so the crowd-only view draws everyone blue)
    arena = env.config.sim.arena_size + 0.5
    for i, human in enumerate(env.humans):
        circle = plt.Circle(human.position, human.radius, fill=False, linewidth=1.5)
        circle.set_color("b" if not show_robot or env.human_visibility[i] else "r")
        ax.add_artist(circle)
        artists.append(circle)
        if -arena <= human.px <= arena and -arena <= human.py <= arena:
            ax.text(human.px - 0.1, human.py - 0.1, str(human.id), color="black", fontsize=12)

    if env.gst_out_traj is not None:
        _draw_human_predictions(env, ax, artists, robot, pred_style, pred_alpha)

    if env.render_data:
        _draw_policy_overlays(
            env, ax, artists, _option(render_cfg, "mppi", None), pred_style, pred_alpha
        )

    frame = None
    if interactive:
        plt.pause(pause)
    else:
        canvas = ax.figure.canvas
        canvas.draw()
        frame = np.asarray(canvas.buffer_rgba()).copy()
    for item in artists:
        item.remove()
    for text in ax.texts:
        text.set_visible(False)
    return frame
