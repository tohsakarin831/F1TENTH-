"""Run a fair full-track Pure Pursuit experiment on the F1TENTH example map."""

from __future__ import annotations

import argparse
import csv
import sys
import time
from argparse import Namespace
from datetime import datetime
from pathlib import Path

import gym
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from f110_gym.envs.base_classes import Integrator


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.path_errors import PathErrorCalculator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="F1TENTH full-track Pure Pursuit experiment"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "examples" / "config_example_map.yaml",
    )
    parser.add_argument(
        "--render",
        action="store_true",
        help="show the interactive simulator window",
    )
    parser.add_argument(
        "--speed-mode",
        choices=("fixed", "waypoint"),
        default="fixed",
    )
    parser.add_argument("--speed", type=float, default=4.0)
    parser.add_argument("--vgain", type=float, default=1.0)
    parser.add_argument("--lookahead", type=float, default=0.8)
    parser.add_argument("--wheelbase", type=float, default=0.3302)
    parser.add_argument("--max-steering", type=float, default=0.4189)
    parser.add_argument("--max-sim-time", type=float, default=180.0)
    return parser.parse_args()


def load_configuration(config_path: Path) -> Namespace:
    resolved = config_path.expanduser().resolve()
    with resolved.open("r", encoding="utf-8") as file:
        values = yaml.load(file, Loader=yaml.FullLoader)

    base = resolved.parent
    values["map_path"] = str((base / values["map_path"]).resolve())
    values["wpt_path"] = str((base / values["wpt_path"]).resolve())
    return Namespace(**values)


def interpolate_column(
    waypoints: np.ndarray,
    index: int,
    fraction: float,
    column: int,
) -> float:
    next_index = (index + 1) % waypoints.shape[0]
    return float(
        (1.0 - fraction) * waypoints[index, column]
        + fraction * waypoints[next_index, column]
    )


def find_lookahead_point(
    reference_xy: np.ndarray,
    segment_index: int,
    segment_fraction: float,
    lookahead_distance: float,
) -> np.ndarray:
    """Walk forward along the closed reference path by the lookahead distance."""
    point_count = reference_xy.shape[0]
    index = int(segment_index) % point_count
    next_index = (index + 1) % point_count
    start = (
        (1.0 - segment_fraction) * reference_xy[index]
        + segment_fraction * reference_xy[next_index]
    )
    remaining = float(lookahead_distance)
    current = start

    # A valid lookahead should be found within one full circuit.
    for _ in range(point_count + 1):
        target = reference_xy[next_index]
        vector = target - current
        length = float(np.linalg.norm(vector))
        if length > 1e-12 and remaining <= length:
            return current + (remaining / length) * vector
        remaining -= length
        index = next_index
        next_index = (index + 1) % point_count
        current = reference_xy[index]

    raise RuntimeError("could not find a lookahead point on the reference path")


def pure_pursuit_steering(
    position: np.ndarray,
    yaw: float,
    lookahead_point: np.ndarray,
    lookahead_distance: float,
    wheelbase: float,
) -> float:
    """Calculate the geometric Pure Pursuit steering command."""
    offset = lookahead_point - position
    lateral_in_vehicle_frame = (
        -np.sin(yaw) * offset[0] + np.cos(yaw) * offset[1]
    )
    return float(
        np.arctan2(
            2.0 * wheelbase * lateral_in_vehicle_frame,
            lookahead_distance**2,
        )
    )


def make_render_callback(reference_xy: np.ndarray):
    from pyglet.gl import GL_POINTS

    drawn_waypoints = []

    def render_callback(env_renderer):
        car_x = env_renderer.cars[0].vertices[::2]
        car_y = env_renderer.cars[0].vertices[1::2]
        top, bottom = max(car_y), min(car_y)
        left, right = min(car_x), max(car_x)
        env_renderer.score_label.x = left
        env_renderer.score_label.y = top - 700
        env_renderer.left = left - 800
        env_renderer.right = right + 800
        env_renderer.top = top + 800
        env_renderer.bottom = bottom - 800

        scaled = 50.0 * reference_xy
        for index, point in enumerate(scaled):
            if len(drawn_waypoints) <= index:
                marker = env_renderer.batch.add(
                    1,
                    GL_POINTS,
                    None,
                    ("v3f/stream", [point[0], point[1], 0.0]),
                    ("c3B/stream", [183, 193, 222]),
                )
                drawn_waypoints.append(marker)
            else:
                drawn_waypoints[index].vertices = [point[0], point[1], 0.0]

    return render_callback


def plot_results(
    output_path: Path,
    records: list[dict[str, float | int | bool]],
    reference_xy: np.ndarray,
) -> None:
    time_values = np.array([float(row["sim_time_s"]) for row in records])
    x_values = np.array([float(row["x_m"]) for row in records])
    y_values = np.array([float(row["y_m"]) for row in records])
    lateral = np.array([float(row["lateral_error_m"]) for row in records])
    heading = np.array([float(row["heading_error_rad"]) for row in records])
    steering = np.array([float(row["steering_angle_rad"]) for row in records])
    actual_speed = np.array([float(row["actual_speed_mps"]) for row in records])
    command_speed = np.array([float(row["command_speed_mps"]) for row in records])

    figure, axes = plt.subplots(2, 2, figsize=(13, 10))
    axes[0, 0].plot(reference_xy[:, 0], reference_xy[:, 1], "k--", label="reference")
    axes[0, 0].plot(x_values, y_values, color="tab:orange", label="Pure Pursuit")
    axes[0, 0].set_aspect("equal", adjustable="box")
    axes[0, 0].set_title("Track")
    axes[0, 0].set_xlabel("x [m]")
    axes[0, 0].set_ylabel("y [m]")

    axes[0, 1].plot(time_values, lateral, label="$e_y$ [m]")
    axes[0, 1].plot(time_values, heading, label="$e_\\psi$ [rad]")
    axes[0, 1].axhline(0.0, color="gray", linewidth=0.8)
    axes[0, 1].set_title("Tracking Errors")
    axes[0, 1].set_xlabel("Time [s]")

    axes[1, 0].plot(time_values, steering, color="tab:green", label="steering")
    axes[1, 0].set_title("Steering")
    axes[1, 0].set_xlabel("Time [s]")
    axes[1, 0].set_ylabel("Steering [rad]")

    axes[1, 1].plot(time_values, actual_speed, label="actual")
    axes[1, 1].plot(time_values, command_speed, "--", label="command")
    axes[1, 1].set_title("Speed")
    axes[1, 1].set_xlabel("Time [s]")
    axes[1, 1].set_ylabel("Speed [m/s]")

    for axis in axes.flat:
        axis.grid(True, alpha=0.3)
        axis.legend()

    figure.suptitle("F1TENTH Pure Pursuit Full-Track Experiment", fontsize=15)
    figure.tight_layout()
    figure.savefig(output_path, dpi=220)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    if args.speed <= 0.0:
        raise ValueError("--speed must be positive")
    if args.vgain <= 0.0:
        raise ValueError("--vgain must be positive")
    if args.lookahead <= 0.0:
        raise ValueError("--lookahead must be positive")
    if args.wheelbase <= 0.0:
        raise ValueError("--wheelbase must be positive")
    if args.max_steering <= 0.0:
        raise ValueError("--max-steering must be positive")

    conf = load_configuration(args.config)
    waypoints = np.loadtxt(
        conf.wpt_path,
        delimiter=conf.wpt_delim,
        skiprows=conf.wpt_rowskip,
    )
    reference_xy = np.column_stack(
        (
            waypoints[:, conf.wpt_xind],
            waypoints[:, conf.wpt_yind],
        )
    )
    path_errors = PathErrorCalculator(reference_xy, closed=True)

    env = gym.make(
        "f110_gym:f110-v0",
        map=conf.map_path,
        map_ext=conf.map_ext,
        num_agents=1,
        timestep=0.01,
        integrator=Integrator.RK4,
    )
    if args.render:
        env.add_render_callback(make_render_callback(reference_xy))

    obs, step_reward, done, info = env.reset(
        np.array([[conf.sx, conf.sy, conf.stheta]])
    )
    if args.render:
        env.render()

    sim_time = 0.0
    start_time = time.perf_counter()
    records: list[dict[str, float | int | bool]] = []

    while not done and sim_time < args.max_sim_time:
        position = np.array([obs["poses_x"][0], obs["poses_y"][0]])
        yaw = float(obs["poses_theta"][0])
        error = path_errors.calculate(position, yaw)
        lookahead_point = find_lookahead_point(
            reference_xy,
            error.segment_index,
            error.segment_fraction,
            args.lookahead,
        )
        reference_speed = interpolate_column(
            waypoints,
            error.segment_index,
            error.segment_fraction,
            conf.wpt_vind,
        )
        if args.speed_mode == "fixed":
            command_speed = args.speed
        else:
            command_speed = args.vgain * reference_speed

        control_start = time.perf_counter()
        raw_steering = pure_pursuit_steering(
            position=position,
            yaw=yaw,
            lookahead_point=lookahead_point,
            lookahead_distance=args.lookahead,
            wheelbase=args.wheelbase,
        )
        steering = float(
            np.clip(raw_steering, -args.max_steering, args.max_steering)
        )
        computation_ms = 1000.0 * (time.perf_counter() - control_start)
        steering_saturated = bool(abs(raw_steering) > args.max_steering)

        obs, step_reward, done, info = env.step(
            np.array([[steering, command_speed]])
        )
        sim_time += float(step_reward)
        records.append(
            {
                "sim_time_s": sim_time,
                "x_m": float(obs["poses_x"][0]),
                "y_m": float(obs["poses_y"][0]),
                "heading_rad": float(obs["poses_theta"][0]),
                "actual_speed_mps": float(obs["linear_vels_x"][0]),
                "command_speed_mps": command_speed,
                "steering_angle_rad": steering,
                "unsaturated_steering_rad": raw_steering,
                "steering_saturated": steering_saturated,
                "lateral_error_m": error.lateral_error,
                "heading_error_rad": error.heading_error,
                "reference_speed_mps": reference_speed,
                "closest_segment": error.segment_index,
                "lookahead_x_m": float(lookahead_point[0]),
                "lookahead_y_m": float(lookahead_point[1]),
                "collision": int(obs["collisions"][0]),
                "lap_count": int(obs["lap_counts"][0]),
                "controller_computation_ms": computation_ms,
            }
        )
        if args.render:
            env.render(mode="human")

    real_time = time.perf_counter() - start_time
    env.close()
    if not records:
        raise RuntimeError("the simulator produced no data")

    lateral = np.array([float(row["lateral_error_m"]) for row in records])
    heading = np.array([float(row["heading_error_rad"]) for row in records])
    steering = np.array([float(row["steering_angle_rad"]) for row in records])
    computation = np.array(
        [float(row["controller_computation_ms"]) for row in records]
    )
    collision = bool(records[-1]["collision"])
    lap_count = int(records[-1]["lap_count"])
    completed = (not collision) and lap_count >= 2
    timed_out = sim_time >= args.max_sim_time and not done

    results_dir = PROJECT_ROOT / "experiments" / "results" / "pure_pursuit_track"
    results_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    speed_label = (
        f"fixed_{args.speed:.2f}"
        if args.speed_mode == "fixed"
        else f"waypoint_vgain_{args.vgain:.3f}"
    )
    run_label = (
        f"{speed_label}_tlad_{args.lookahead:.3f}"
        .replace(".", "p")
    )
    csv_path = results_dir / f"pure_pursuit_track_{run_label}_{timestamp}.csv"
    plot_path = results_dir / f"pure_pursuit_track_{run_label}_{timestamp}.png"

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)
    plot_results(plot_path, records, reference_xy)

    lateral_rmse = float(np.sqrt(np.mean(np.square(lateral))))
    heading_rmse = float(np.sqrt(np.mean(np.square(heading))))
    max_lateral = float(np.max(np.abs(lateral)))
    steering_smoothness = (
        float(np.sqrt(np.mean(np.square(np.diff(steering)))))
        if steering.size > 1
        else 0.0
    )
    saturation_count = sum(bool(row["steering_saturated"]) for row in records)

    print("\n=== Pure Pursuit Full-Track Experiment Result ===")
    print(f"Speed mode: {args.speed_mode}")
    print(f"Command setting: {speed_label.replace('.', 'p')}")
    print(f"Lookahead distance: {args.lookahead:.3f} m")
    print(f"Completed: {'yes' if completed else 'no'}")
    print(f"Collision: {'yes' if collision else 'no'}")
    print(f"Timed out: {'yes' if timed_out else 'no'}")
    print(f"Lap count: {lap_count}")
    print(f"Sim elapsed time: {sim_time:.3f} s")
    print(f"Real elapsed time: {real_time:.3f} s")
    print(f"Lateral RMSE: {lateral_rmse:.6f} m")
    print(f"Maximum |lateral error|: {max_lateral:.6f} m")
    print(f"Heading RMSE: {heading_rmse:.6f} rad")
    print(f"Steering smoothness: {steering_smoothness:.6f} rad/step")
    print(f"Saturated samples: {saturation_count}")
    print(f"Mean controller time: {np.mean(computation):.6f} ms")
    print(f"Maximum controller time: {np.max(computation):.6f} ms")
    print(f"CSV saved to: {csv_path}")
    print(f"Figure saved to: {plot_path}")


if __name__ == "__main__":
    main()
