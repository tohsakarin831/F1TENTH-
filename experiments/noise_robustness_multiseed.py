"""Repeat localization-noise robustness experiments over multiple seeds."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from noise_robustness_experiment import (
    DEFAULT_CASES,
    PROJECT_ROOT,
    load_configuration,
    run_case,
    select_controllers,
)


DEFAULT_SEEDS = (12345, 23456, 34567, 45678, 56789)
AGGREGATED_METRICS = (
    "steady_lateral_rmse_m",
    "heading_rmse_rad",
    "steering_smoothness_rad_per_step",
    "saturation_percent",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Repeat localization-noise tests over multiple random seeds"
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
        "--seeds",
        type=int,
        nargs="+",
        default=list(DEFAULT_SEEDS),
    )
    parser.add_argument(
        "--controller",
        choices=("both", "pure_pursuit", "lqr"),
        default="both",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "experiments/results/noise_robustness_multiseed",
    )
    return parser.parse_args()


def save_rows(
    path: Path,
    rows: list[dict[str, float | int | str]],
) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def aggregate(
    rows: list[dict[str, float | int | str]],
) -> list[dict[str, float | int | str]]:
    controllers = tuple(dict.fromkeys(str(row["controller"]) for row in rows))
    cases = tuple(dict.fromkeys(str(row["noise_case"]) for row in rows))
    aggregated: list[dict[str, float | int | str]] = []

    for controller in controllers:
        for case_name in cases:
            selected = [
                row
                for row in rows
                if str(row["controller"]) == controller
                and str(row["noise_case"]) == case_name
            ]
            result: dict[str, float | int | str] = {
                "controller": controller,
                "noise_case": case_name,
                "position_noise_std_m": float(
                    selected[0]["position_noise_std_m"]
                ),
                "yaw_noise_std_rad": float(selected[0]["yaw_noise_std_rad"]),
                "repeat_count": len(selected),
                "completion_count": sum(
                    str(row["completed"]) == "yes" for row in selected
                ),
                "completion_rate_percent": 100.0
                * sum(str(row["completed"]) == "yes" for row in selected)
                / len(selected),
                "collision_count": sum(
                    str(row["collision"]) == "yes" for row in selected
                ),
            }
            for metric in AGGREGATED_METRICS:
                values = np.array(
                    [float(row[metric]) for row in selected],
                    dtype=float,
                )
                result[f"{metric}_mean"] = float(np.mean(values))
                result[f"{metric}_std"] = float(np.std(values, ddof=1))
            aggregated.append(result)
    return aggregated


def plot_aggregated(
    path: Path,
    rows: list[dict[str, float | int | str]],
) -> None:
    controllers = tuple(dict.fromkeys(str(row["controller"]) for row in rows))
    cases = tuple(dict.fromkeys(str(row["noise_case"]) for row in rows))
    x_positions = np.arange(len(cases))
    colors = {"Pure Pursuit": "tab:orange", "LQR (R=3)": "tab:blue"}
    plot_specs = (
        (
            "steady_lateral_rmse_m",
            "Steady Lateral RMSE",
            "Mean RMSE [m]",
        ),
        ("heading_rmse_rad", "Heading RMSE", "Mean RMSE [rad]"),
        (
            "steering_smoothness_rad_per_step",
            "Steering Roughness",
            "Mean RMS $\\Delta\\delta$ [rad/step]",
        ),
    )

    figure, axes = plt.subplots(2, 2, figsize=(14, 10))
    for axis, (metric, title, ylabel) in zip(axes.flat[:3], plot_specs):
        for controller in controllers:
            selected = [
                row for row in rows if str(row["controller"]) == controller
            ]
            means = np.array(
                [float(row[f"{metric}_mean"]) for row in selected]
            )
            stds = np.array(
                [float(row[f"{metric}_std"]) for row in selected]
            )
            axis.errorbar(
                x_positions,
                means,
                yerr=stds,
                marker="o",
                linewidth=1.8,
                capsize=4,
                color=colors[controller],
                label=controller,
            )
        axis.set_xticks(x_positions, cases)
        axis.set_title(title)
        axis.set_ylabel(ylabel)
        axis.grid(True, alpha=0.25)
        axis.legend()

    completion_axis = axes[1, 1]
    width = 0.36
    for index, controller in enumerate(controllers):
        selected = [
            row for row in rows if str(row["controller"]) == controller
        ]
        values = np.array(
            [float(row["completion_rate_percent"]) for row in selected]
        )
        offset = (-0.5 + index) * width
        completion_axis.bar(
            x_positions + offset,
            values,
            width,
            color=colors[controller],
            label=controller,
        )
        for x_value, value in zip(x_positions + offset, values):
            completion_axis.text(
                x_value,
                value + 2.0,
                f"{value:.0f}%",
                ha="center",
                fontsize=8,
            )
    completion_axis.set_xticks(x_positions, cases)
    completion_axis.set_ylim(0.0, 112.0)
    completion_axis.set_title("Completion Rate")
    completion_axis.set_ylabel("Successful runs [%]")
    completion_axis.grid(True, alpha=0.25)

    repeat_count = int(rows[0]["repeat_count"])
    figure.suptitle(
        f"Localization-Noise Robustness: Mean ± SD over {repeat_count} Seeds",
        fontsize=15,
    )
    figure.tight_layout()
    figure.savefig(path, dpi=220)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("--seeds must not contain duplicates")
    if len(args.seeds) < 2:
        raise ValueError("at least two seeds are required")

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

    run_rows: list[dict[str, float | int | str]] = []
    total = len(args.seeds) * len(DEFAULT_CASES) * len(controllers)
    run_index = 0
    for seed in args.seeds:
        args.seed = seed
        seed_dir = output_dir / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        for noise_case in DEFAULT_CASES:
            for controller_name in controllers:
                run_index += 1
                print(
                    f"[{run_index:02d}/{total}] seed={seed}, "
                    f"controller={controller_name}, case={noise_case.name}"
                )
                result = run_case(
                    controller_name,
                    noise_case,
                    args,
                    conf,
                    waypoints,
                    reference_xy,
                    seed_dir,
                )
                result["seed"] = seed
                run_rows.append(result)
                print(
                    f"  completed={result['completed']}, "
                    f"steady_RMSE={result['steady_lateral_rmse_m']:.6f} m"
                )

    run_summary_path = output_dir / "noise_multiseed_runs.csv"
    save_rows(run_summary_path, run_rows)
    aggregated_rows = aggregate(run_rows)
    aggregate_path = output_dir / "noise_multiseed_aggregate.csv"
    figure_path = output_dir / "noise_multiseed_aggregate.png"
    save_rows(aggregate_path, aggregated_rows)
    plot_aggregated(figure_path, aggregated_rows)

    print("\n=== Multi-Seed Noise Robustness Complete ===")
    print(f"Run summary saved to: {run_summary_path}")
    print(f"Aggregate summary saved to: {aggregate_path}")
    print(f"Figure saved to: {figure_path}")


if __name__ == "__main__":
    main()
