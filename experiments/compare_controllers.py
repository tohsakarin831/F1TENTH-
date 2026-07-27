"""Compare Pure Pursuit and LQR full-track experiment CSV files."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PP = (
    PROJECT_ROOT
    / "experiments/results/pure_pursuit_track/"
    "pure_pursuit_track_fixed_4p00_tlad_0p800_20260725_102240.csv"
)
DEFAULT_LQR = (
    PROJECT_ROOT
    / "experiments/results/lqr_track/"
    "lqr_track_fixed_4p00_20260725_012616.csv"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare matched Pure Pursuit and LQR experiments"
    )
    parser.add_argument("--pure-pursuit-csv", type=Path, default=DEFAULT_PP)
    parser.add_argument("--lqr-csv", type=Path, default=DEFAULT_LQR)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "experiments/results/controller_comparison",
    )
    parser.add_argument(
        "--ignore-initial-seconds",
        type=float,
        default=5.0,
        help="initial interval excluded from the steady-state RMSE",
    )
    return parser.parse_args()


def read_csv(path: Path) -> dict[str, np.ndarray]:
    with path.expanduser().resolve().open("r", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError(f"CSV contains no samples: {path}")

    numeric_fields = (
        "sim_time_s",
        "x_m",
        "y_m",
        "actual_speed_mps",
        "command_speed_mps",
        "steering_angle_rad",
        "lateral_error_m",
        "heading_error_rad",
        "controller_computation_ms",
        "collision",
        "lap_count",
    )
    data = {
        field: np.array([float(row[field]) for row in rows], dtype=float)
        for field in numeric_fields
    }
    data["steering_saturated"] = np.array(
        [
            str(row["steering_saturated"]).strip().lower()
            in {"true", "1", "yes"}
            for row in rows
        ],
        dtype=bool,
    )
    return data


def metrics(
    data: dict[str, np.ndarray],
    ignore_initial_seconds: float,
) -> dict[str, float | int | str]:
    time_values = data["sim_time_s"]
    lateral = data["lateral_error_m"]
    heading = data["heading_error_rad"]
    steering = data["steering_angle_rad"]
    computation = data["controller_computation_ms"]
    steady_mask = time_values >= ignore_initial_seconds
    steady_lateral = lateral[steady_mask]
    if not steady_lateral.size:
        steady_lateral = lateral

    collision = bool(data["collision"][-1])
    lap_count = int(data["lap_count"][-1])
    completed = (not collision) and lap_count >= 2
    return {
        "completed": "yes" if completed else "no",
        "collision": "yes" if collision else "no",
        "lap_count": lap_count,
        "sim_time_s": float(time_values[-1]),
        "lateral_rmse_m": float(np.sqrt(np.mean(np.square(lateral)))),
        "steady_lateral_rmse_m": float(
            np.sqrt(np.mean(np.square(steady_lateral)))
        ),
        "maximum_lateral_error_m": float(np.max(np.abs(lateral))),
        "heading_rmse_rad": float(np.sqrt(np.mean(np.square(heading)))),
        "steering_smoothness_rad_per_step": (
            float(np.sqrt(np.mean(np.square(np.diff(steering)))))
            if steering.size > 1
            else 0.0
        ),
        "saturated_samples": int(np.count_nonzero(data["steering_saturated"])),
        "mean_controller_time_ms": float(np.mean(computation)),
        "maximum_controller_time_ms": float(np.max(computation)),
    }


def save_summary(
    path: Path,
    controller_metrics: dict[str, dict[str, float | int | str]],
) -> None:
    rows = [
        {"controller": controller, **values}
        for controller, values in controller_metrics.items()
    ]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_comparison(
    path: Path,
    datasets: dict[str, dict[str, np.ndarray]],
    controller_metrics: dict[str, dict[str, float | int | str]],
    ignore_initial_seconds: float,
) -> None:
    colors = {"Pure Pursuit": "tab:orange", "LQR (R=3)": "tab:blue"}
    figure, axes = plt.subplots(2, 2, figsize=(14, 10))

    for name, data in datasets.items():
        color = colors[name]
        axes[0, 0].plot(
            data["x_m"],
            data["y_m"],
            color=color,
            linewidth=1.2,
            label=name,
        )
        axes[0, 1].plot(
            data["sim_time_s"],
            data["lateral_error_m"],
            color=color,
            linewidth=1.0,
            label=name,
        )
        axes[1, 0].plot(
            data["sim_time_s"],
            data["steering_angle_rad"],
            color=color,
            linewidth=0.9,
            label=name,
        )

    axes[0, 0].set_aspect("equal", adjustable="box")
    axes[0, 0].set_title("Vehicle Trajectory")
    axes[0, 0].set_xlabel("x [m]")
    axes[0, 0].set_ylabel("y [m]")

    axes[0, 1].axvspan(
        0.0,
        ignore_initial_seconds,
        color="gray",
        alpha=0.12,
        label="initial interval",
    )
    axes[0, 1].axhline(0.0, color="gray", linewidth=0.8)
    axes[0, 1].set_title("Signed Lateral Error")
    axes[0, 1].set_xlabel("Simulation time [s]")
    axes[0, 1].set_ylabel("$e_y$ [m]")

    axes[1, 0].set_title("Steering Command")
    axes[1, 0].set_xlabel("Simulation time [s]")
    axes[1, 0].set_ylabel("Steering [rad]")

    metric_names = (
        "steady_lateral_rmse_m",
        "heading_rmse_rad",
        "steering_smoothness_rad_per_step",
        "mean_controller_time_ms",
    )
    display_names = (
        "Steady lateral\nRMSE",
        "Heading\nRMSE",
        "Steering\nroughness",
        "Mean compute\ntime",
    )
    pp_values = np.array(
        [float(controller_metrics["Pure Pursuit"][key]) for key in metric_names]
    )
    lqr_values = np.array(
        [float(controller_metrics["LQR (R=3)"][key]) for key in metric_names]
    )
    reference = np.maximum(pp_values, lqr_values)
    pp_normalized = 100.0 * pp_values / reference
    lqr_normalized = 100.0 * lqr_values / reference
    x_positions = np.arange(len(metric_names))
    width = 0.36
    axes[1, 1].bar(
        x_positions - width / 2,
        pp_normalized,
        width,
        color=colors["Pure Pursuit"],
        label="Pure Pursuit",
    )
    axes[1, 1].bar(
        x_positions + width / 2,
        lqr_normalized,
        width,
        color=colors["LQR (R=3)"],
        label="LQR (R=3)",
    )
    axes[1, 1].set_xticks(x_positions, display_names)
    axes[1, 1].set_ylim(0.0, 112.0)
    axes[1, 1].set_ylabel("Normalized value [% of larger value]")
    axes[1, 1].set_title("Lower Is Better")
    for index, (pp_value, lqr_value) in enumerate(
        zip(pp_normalized, lqr_normalized)
    ):
        axes[1, 1].text(
            index - width / 2,
            pp_value + 2.0,
            f"{pp_value:.1f}%",
            ha="center",
            fontsize=8,
        )
        axes[1, 1].text(
            index + width / 2,
            lqr_value + 2.0,
            f"{lqr_value:.1f}%",
            ha="center",
            fontsize=8,
        )

    for axis in (axes[0, 0], axes[0, 1], axes[1, 0]):
        axis.grid(True, alpha=0.25)
        axis.legend()
    axes[1, 1].grid(True, alpha=0.25)

    figure.suptitle(
        "Pure Pursuit vs LQR at Fixed 4.0 m/s",
        fontsize=15,
    )
    figure.tight_layout()
    figure.savefig(path, dpi=220)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    if args.ignore_initial_seconds < 0.0:
        raise ValueError("--ignore-initial-seconds cannot be negative")

    datasets = {
        "Pure Pursuit": read_csv(args.pure_pursuit_csv),
        "LQR (R=3)": read_csv(args.lqr_csv),
    }
    controller_metrics = {
        name: metrics(data, args.ignore_initial_seconds)
        for name, data in datasets.items()
    }

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "controller_comparison.csv"
    figure_path = output_dir / "controller_comparison.png"
    save_summary(summary_path, controller_metrics)
    plot_comparison(
        figure_path,
        datasets,
        controller_metrics,
        args.ignore_initial_seconds,
    )

    print("=== Controller Comparison ===")
    for name, values in controller_metrics.items():
        print(
            f"{name}: completed={values['completed']}, "
            f"lateral_RMSE={values['lateral_rmse_m']:.6f} m, "
            f"steady_RMSE={values['steady_lateral_rmse_m']:.6f} m, "
            f"heading_RMSE={values['heading_rmse_rad']:.6f} rad, "
            f"smoothness={values['steering_smoothness_rad_per_step']:.6f} rad/step, "
            f"mean_time={values['mean_controller_time_ms']:.6f} ms"
        )
    print(f"Summary saved to: {summary_path}")
    print(f"Figure saved to: {figure_path}")


if __name__ == "__main__":
    main()
