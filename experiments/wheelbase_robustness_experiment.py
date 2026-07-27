"""Compare Pure Pursuit and LQR under vehicle wheelbase mismatch."""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import gym
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from f110_gym.envs.base_classes import Integrator


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from controllers.lqr_controller import LQRController
from models.error_state_model import ErrorState, LinearErrorStateModel
from models.path_errors import PathErrorCalculator
from pure_pursuit_track_experiment import (
    find_lookahead_point,
    interpolate_column,
    load_configuration,
    pure_pursuit_steering,
)


DEFAULT_WHEELBASE_ERRORS_PERCENT = (-20, -10, 0, 10, 20)
NOMINAL_VEHICLE_PARAMS = {
    "mu": 1.0489,
    "C_Sf": 4.718,
    "C_Sr": 5.4562,
    "lf": 0.15875,
    "lr": 0.17145,
    "h": 0.074,
    "m": 3.74,
    "I": 0.04712,
    "s_min": -0.4189,
    "s_max": 0.4189,
    "sv_min": -3.2,
    "sv_max": 3.2,
    "v_switch": 7.319,
    "a_max": 9.51,
    "v_min": -5.0,
    "v_max": 20.0,
    "width": 0.31,
    "length": 0.58,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="F1TENTH wheelbase-mismatch robustness experiment"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "examples/config_example_map.yaml",
    )
    parser.add_argument("--speed", type=float, default=4.0)
    parser.add_argument("--lookahead", type=float, default=0.8)
    parser.add_argument("--wheelbase", type=float, default=0.3302)
    parser.add_argument("--max-steering", type=float, default=0.4189)
    parser.add_argument("--q-lateral", type=float, default=10.0)
    parser.add_argument("--q-heading", type=float, default=3.0)
    parser.add_argument("--r-steering", type=float, default=3.0)
    parser.add_argument("--min-design-speed", type=float, default=0.5)
    parser.add_argument("--max-sim-time", type=float, default=180.0)
    parser.add_argument("--ignore-initial-seconds", type=float, default=5.0)
    parser.add_argument(
        "--wheelbase-errors-percent",
        type=int,
        nargs="+",
        default=list(DEFAULT_WHEELBASE_ERRORS_PERCENT),
    )
    parser.add_argument(
        "--controller",
        choices=("both", "pure_pursuit", "lqr"),
        default="both",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "experiments/results/wheelbase_robustness",
    )
    return parser.parse_args()


def select_controllers(choice: str) -> tuple[str, ...]:
    if choice == "both":
        return ("Pure Pursuit", "LQR (R=3)")
    if choice == "pure_pursuit":
        return ("Pure Pursuit",)
    return ("LQR (R=3)",)


def run_case(
    controller_name: str,
    wheelbase_error_percent: int,
    args: argparse.Namespace,
    conf,
    waypoints: np.ndarray,
    reference_xy: np.ndarray,
    output_dir: Path,
) -> dict[str, float | int | str]:
    dt = 0.01
    wheelbase_scale = 1.0 + wheelbase_error_percent / 100.0
    true_wheelbase = args.wheelbase * wheelbase_scale
    vehicle_params = dict(NOMINAL_VEHICLE_PARAMS)
    vehicle_params["lf"] *= wheelbase_scale
    vehicle_params["lr"] *= wheelbase_scale
    path_errors = PathErrorCalculator(reference_xy, closed=True)
    model = LinearErrorStateModel(
        wheelbase=args.wheelbase,
        dt=dt,
        discretization="euler",
    )
    lqr = LQRController(
        model=model,
        q=np.diag([args.q_lateral, args.q_heading]),
        r=np.array([[args.r_steering]]),
        max_steering=args.max_steering,
    )

    env = gym.make(
        "f110_gym:f110-v0",
        map=conf.map_path,
        map_ext=conf.map_ext,
        num_agents=1,
        timestep=dt,
        integrator=Integrator.RK4,
        params=vehicle_params,
    )
    obs, step_reward, done, info = env.reset(
        np.array([[conf.sx, conf.sy, conf.stheta]])
    )
    sim_time = 0.0
    real_start = time.perf_counter()
    records: list[dict[str, float | int | bool | str]] = []

    while not done and sim_time < args.max_sim_time:
        position = np.array([obs["poses_x"][0], obs["poses_y"][0]])
        yaw = float(obs["poses_theta"][0])
        error = path_errors.calculate(position, yaw)

        control_start = time.perf_counter()
        if controller_name == "Pure Pursuit":
            lookahead_point = find_lookahead_point(
                reference_xy,
                error.segment_index,
                error.segment_fraction,
                args.lookahead,
            )
            raw_steering = pure_pursuit_steering(
                position=position,
                yaw=yaw,
                lookahead_point=lookahead_point,
                lookahead_distance=args.lookahead,
                wheelbase=args.wheelbase,
            )
        else:
            curvature = interpolate_column(
                waypoints,
                error.segment_index,
                error.segment_fraction,
                4,
            )
            actual_speed = abs(float(obs["linear_vels_x"][0]))
            command = lqr.command(
                state=ErrorState(
                    lateral_error=error.lateral_error,
                    heading_error=error.heading_error,
                ),
                speed=max(actual_speed, args.min_design_speed),
                reference_curvature=curvature,
                feedforward_mode="geometric",
            )
            raw_steering = command.unsaturated

        computed_steering = float(
            np.clip(raw_steering, -args.max_steering, args.max_steering)
        )
        computation_ms = 1000.0 * (time.perf_counter() - control_start)
        computed_saturated = bool(abs(raw_steering) > args.max_steering)
        applied_steering = computed_steering

        obs, step_reward, done, info = env.step(
            np.array([[applied_steering, args.speed]])
        )
        sim_time += float(step_reward)
        records.append(
            {
                "controller": controller_name,
                "wheelbase_error_percent": wheelbase_error_percent,
                "nominal_wheelbase_m": args.wheelbase,
                "true_wheelbase_m": true_wheelbase,
                "sim_time_s": sim_time,
                "x_m": position[0],
                "y_m": position[1],
                "yaw_rad": yaw,
                "actual_speed_mps": float(obs["linear_vels_x"][0]),
                "command_speed_mps": args.speed,
                "computed_steering_rad": computed_steering,
                "applied_steering_rad": applied_steering,
                "unsaturated_steering_rad": raw_steering,
                "computed_steering_saturated": computed_saturated,
                "lateral_error_m": error.lateral_error,
                "heading_error_rad": error.heading_error,
                "collision": int(obs["collisions"][0]),
                "lap_count": int(obs["lap_counts"][0]),
                "controller_computation_ms": computation_ms,
            }
        )

    real_time = time.perf_counter() - real_start
    env.close()
    if not records:
        raise RuntimeError("the simulator produced no data")

    safe_controller = (
        "pure_pursuit" if controller_name == "Pure Pursuit" else "lqr_r3"
    )
    error_tag = f"{wheelbase_error_percent:+03d}".replace("+", "p").replace("-", "m")
    detail_path = output_dir / f"{safe_controller}_wheelbase_{error_tag}pct.csv"
    with detail_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    time_values = np.array([float(row["sim_time_s"]) for row in records])
    lateral = np.array([float(row["lateral_error_m"]) for row in records])
    heading = np.array([float(row["heading_error_rad"]) for row in records])
    applied = np.array(
        [float(row["applied_steering_rad"]) for row in records]
    )
    computation = np.array(
        [float(row["controller_computation_ms"]) for row in records]
    )
    steady_mask = time_values >= args.ignore_initial_seconds
    steady_lateral = lateral[steady_mask]
    if not steady_lateral.size:
        steady_lateral = lateral

    collision = bool(records[-1]["collision"])
    lap_count = int(records[-1]["lap_count"])
    completed = (not collision) and lap_count >= 2
    timed_out = sim_time >= args.max_sim_time and not done
    smoothness = (
        float(np.sqrt(np.mean(np.square(np.diff(applied)))))
        if applied.size > 1
        else 0.0
    )
    saturation_count = sum(
        bool(row["computed_steering_saturated"]) for row in records
    )
    return {
        "controller": controller_name,
        "wheelbase_error_percent": wheelbase_error_percent,
        "nominal_wheelbase_m": args.wheelbase,
        "true_wheelbase_m": true_wheelbase,
        "completed": "yes" if completed else "no",
        "collision": "yes" if collision else "no",
        "timed_out": "yes" if timed_out else "no",
        "lap_count": lap_count,
        "sim_time_s": sim_time,
        "real_time_s": real_time,
        "lateral_rmse_m": float(np.sqrt(np.mean(np.square(lateral)))),
        "steady_lateral_rmse_m": float(
            np.sqrt(np.mean(np.square(steady_lateral)))
        ),
        "maximum_lateral_error_m": float(np.max(np.abs(lateral))),
        "heading_rmse_rad": float(np.sqrt(np.mean(np.square(heading)))),
        "steering_smoothness_rad_per_step": smoothness,
        "saturated_samples": int(saturation_count),
        "saturation_percent": float(100.0 * saturation_count / len(records)),
        "mean_controller_time_ms": float(np.mean(computation)),
        "maximum_controller_time_ms": float(np.max(computation)),
        "detail_csv": str(detail_path),
    }


def save_summary(
    path: Path,
    rows: list[dict[str, float | int | str]],
) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_summary(
    path: Path,
    rows: list[dict[str, float | int | str]],
) -> None:
    controllers = tuple(dict.fromkeys(str(row["controller"]) for row in rows))
    errors = tuple(
        dict.fromkeys(int(row["wheelbase_error_percent"]) for row in rows)
    )
    x_positions = np.arange(len(errors))
    colors = {"Pure Pursuit": "tab:orange", "LQR (R=3)": "tab:blue"}
    specs = (
        ("steady_lateral_rmse_m", "Steady Lateral RMSE", "RMSE [m]"),
        ("heading_rmse_rad", "Heading RMSE", "RMSE [rad]"),
        (
            "steering_smoothness_rad_per_step",
            "Applied Steering Roughness",
            "RMS $\\Delta\\delta$ [rad/step]",
        ),
    )
    figure, axes = plt.subplots(2, 2, figsize=(14, 10))

    for axis, (metric, title, ylabel) in zip(axes.flat[:3], specs):
        for controller in controllers:
            selected = [
                row for row in rows if str(row["controller"]) == controller
            ]
            values = [float(row[metric]) for row in selected]
            completed = [str(row["completed"]) == "yes" for row in selected]
            axis.plot(
                x_positions,
                values,
                marker="o",
                linewidth=1.8,
                color=colors[controller],
                label=controller,
            )
            for x_value, value, did_complete in zip(
                x_positions,
                values,
                completed,
            ):
                if not did_complete:
                    axis.scatter(
                        [x_value],
                        [value],
                        marker="x",
                        s=80,
                        linewidths=2.0,
                        color=colors[controller],
                    )
        axis.set_xticks(x_positions, [f"{error:+d}" for error in errors])
        axis.set_title(title)
        axis.set_xlabel("True wheelbase error [%]")
        axis.set_ylabel(ylabel)
        axis.grid(True, alpha=0.25)
        axis.legend()

    status_axis = axes[1, 1]
    width = 0.36
    for index, controller in enumerate(controllers):
        selected = [
            row for row in rows if str(row["controller"]) == controller
        ]
        values = [
            100.0 if str(row["completed"]) == "yes" else 0.0
            for row in selected
        ]
        offset = (-0.5 + index) * width
        status_axis.bar(
            x_positions + offset,
            values,
            width,
            color=colors[controller],
            label=controller,
        )
        for x_value, value in zip(x_positions + offset, values):
            status_axis.text(
                x_value,
                value + 2.0,
                f"{value:.0f}%",
                ha="center",
                fontsize=8,
            )
    status_axis.set_xticks(x_positions, [f"{error:+d}" for error in errors])
    status_axis.set_ylim(0.0, 112.0)
    status_axis.set_title("Completion")
    status_axis.set_xlabel("True wheelbase error [%]")
    status_axis.set_ylabel("Completed [%]")
    status_axis.grid(True, alpha=0.25)

    figure.suptitle(
        "Wheelbase-Mismatch Robustness at Fixed 4.0 m/s",
        fontsize=15,
    )
    figure.tight_layout()
    figure.savefig(path, dpi=220)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    if any(error <= -100 for error in args.wheelbase_errors_percent):
        raise ValueError("wheelbase error must be greater than -100 percent")
    if len(set(args.wheelbase_errors_percent)) != len(args.wheelbase_errors_percent):
        raise ValueError("--wheelbase-errors-percent must not contain duplicates")
    if args.speed <= 0.0:
        raise ValueError("--speed must be positive")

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
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    controllers = select_controllers(args.controller)

    rows: list[dict[str, float | int | str]] = []
    total = len(args.wheelbase_errors_percent) * len(controllers)
    run_index = 0
    for wheelbase_error_percent in args.wheelbase_errors_percent:
        for controller_name in controllers:
            run_index += 1
            print(
                f"[{run_index:02d}/{total}] "
                f"controller={controller_name}, wheelbase_error={wheelbase_error_percent:+d}%"
            )
            result = run_case(
                controller_name,
                wheelbase_error_percent,
                args,
                conf,
                waypoints,
                reference_xy,
                output_dir,
            )
            rows.append(result)
            print(
                f"  completed={result['completed']}, "
                f"steady_RMSE={result['steady_lateral_rmse_m']:.6f} m, "
                f"smoothness={result['steering_smoothness_rad_per_step']:.6f}"
            )

    summary_path = output_dir / "wheelbase_robustness_summary.csv"
    figure_path = output_dir / "wheelbase_robustness_summary.png"
    save_summary(summary_path, rows)
    plot_summary(figure_path, rows)

    print("\n=== Wheelbase Robustness Complete ===")
    print(f"Summary saved to: {summary_path}")
    print(f"Figure saved to: {figure_path}")


if __name__ == "__main__":
    main()
