"""Create publication-ready comparison plots for LQR R=1 versus R=3."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = PROJECT_ROOT / "experiments" / "results" / "lqr_track"
BEFORE_CSV = RESULTS_ROOT / "lqr_track_fixed_4p00_20260725_005630.csv"
AFTER_CSV = RESULTS_ROOT / "lqr_track_fixed_4p00_20260725_012616.csv"
WAYPOINTS = PROJECT_ROOT / "examples" / "example_waypoints.csv"
OUTPUT_DIR = PROJECT_ROOT / "experiments" / "results" / "lqr_comparison"


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError(f"empty CSV: {path}")
    return rows


def values(rows: list[dict[str, str]], key: str) -> np.ndarray:
    return np.array([float(row[key]) for row in rows], dtype=float)


def bool_value(text: str) -> bool:
    return text.strip().lower() in {"1", "true", "yes"}


def metrics(rows: list[dict[str, str]]) -> dict[str, float | int | bool]:
    lateral = values(rows, "lateral_error_m")
    heading = values(rows, "heading_error_rad")
    steering = values(rows, "steering_angle_rad")
    saturated = sum(bool_value(row["steering_saturated"]) for row in rows)
    collision = bool_value(rows[-1]["collision"])
    lap_count = int(float(rows[-1]["lap_count"]))
    return {
        "completed": (not collision) and lap_count >= 2,
        "collision": collision,
        "sim_time_s": float(rows[-1]["sim_time_s"]),
        "lateral_rmse_m": float(np.sqrt(np.mean(np.square(lateral)))),
        "heading_rmse_rad": float(np.sqrt(np.mean(np.square(heading)))),
        "steering_smoothness_rad_per_step": float(
            np.sqrt(np.mean(np.square(np.diff(steering))))
        ),
        "saturated_samples": saturated,
        "saturation_ratio_percent": 100.0 * saturated / len(rows),
    }


def save_metrics(
    path: Path,
    before_metrics: dict[str, float | int | bool],
    after_metrics: dict[str, float | int | bool],
) -> None:
    fields = ["configuration", *before_metrics.keys()]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerow({"configuration": "R=1 before", **before_metrics})
        writer.writerow({"configuration": "R=3 after", **after_metrics})


def main() -> None:
    before = load_rows(BEFORE_CSV)
    after = load_rows(AFTER_CSV)
    before_metrics = metrics(before)
    after_metrics = metrics(after)
    waypoints = np.loadtxt(WAYPOINTS, delimiter=";", skiprows=3)
    reference_x = waypoints[:, 1]
    reference_y = waypoints[:, 2]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    metrics_path = OUTPUT_DIR / "lqr_before_after_metrics.csv"
    figure_path = OUTPUT_DIR / "lqr_before_after_comparison.png"
    save_metrics(metrics_path, before_metrics, after_metrics)

    before_time = values(before, "sim_time_s")
    after_time = values(after, "sim_time_s")
    transient_limit = 6.0
    before_transient = before_time <= transient_limit
    after_transient = after_time <= transient_limit

    figure, axes = plt.subplots(2, 2, figsize=(14, 10))

    track_axis = axes[0, 0]
    track_axis.plot(
        reference_x,
        reference_y,
        color="0.35",
        linestyle="--",
        linewidth=1.3,
        label="Reference",
    )
    track_axis.plot(
        values(before, "x_m"),
        values(before, "y_m"),
        color="#d62728",
        linewidth=2.2,
        label="Before: R=1 (collision)",
    )
    track_axis.plot(
        values(after, "x_m"),
        values(after, "y_m"),
        color="#1f77b4",
        linewidth=1.8,
        label="After: R=3 (completed)",
    )
    track_axis.scatter(
        values(before, "x_m")[-1],
        values(before, "y_m")[-1],
        color="#d62728",
        marker="x",
        s=100,
        linewidths=2.5,
        label="Collision point",
        zorder=5,
    )
    track_axis.set_aspect("equal", adjustable="box")
    track_axis.set_title("Full-Track Result")
    track_axis.set_xlabel("x [m]")
    track_axis.set_ylabel("y [m]")

    error_axis = axes[0, 1]
    error_axis.plot(
        before_time[before_transient],
        values(before, "lateral_error_m")[before_transient],
        color="#d62728",
        linewidth=2.0,
        label="R=1",
    )
    error_axis.plot(
        after_time[after_transient],
        values(after, "lateral_error_m")[after_transient],
        color="#1f77b4",
        linewidth=2.0,
        label="R=3",
    )
    error_axis.axhline(0.0, color="0.5", linewidth=0.8)
    error_axis.set_title("Initial Lateral-Error Response")
    error_axis.set_xlabel("Time [s]")
    error_axis.set_ylabel("$e_y$ [m]")
    error_axis.set_xlim(0.0, transient_limit)

    steering_axis = axes[1, 0]
    steering_axis.plot(
        before_time[before_transient],
        values(before, "steering_angle_rad")[before_transient],
        color="#d62728",
        linewidth=1.8,
        label="R=1 executed",
    )
    steering_axis.plot(
        after_time[after_transient],
        values(after, "steering_angle_rad")[after_transient],
        color="#1f77b4",
        linewidth=1.8,
        label="R=3 executed",
    )
    steering_axis.plot(
        before_time[before_transient],
        values(before, "unsaturated_steering_rad")[before_transient],
        color="#d62728",
        linestyle=":",
        linewidth=1.1,
        alpha=0.75,
        label="R=1 requested",
    )
    steering_axis.axhline(0.4189, color="0.4", linestyle="--", linewidth=1.0)
    steering_axis.axhline(-0.4189, color="0.4", linestyle="--", linewidth=1.0)
    steering_axis.set_title("Initial Steering Response")
    steering_axis.set_xlabel("Time [s]")
    steering_axis.set_ylabel("Steering [rad]")
    steering_axis.set_xlim(0.0, transient_limit)

    summary_axis = axes[1, 1]
    categories = [
        "Lateral\nRMSE",
        "Heading\nRMSE",
        "Steering\nroughness",
        "Saturation\nratio",
    ]
    before_values = np.array(
        [
            float(before_metrics["lateral_rmse_m"]),
            float(before_metrics["heading_rmse_rad"]),
            float(before_metrics["steering_smoothness_rad_per_step"]),
            float(before_metrics["saturation_ratio_percent"]),
        ]
    )
    after_values = np.array(
        [
            float(after_metrics["lateral_rmse_m"]),
            float(after_metrics["heading_rmse_rad"]),
            float(after_metrics["steering_smoothness_rad_per_step"]),
            float(after_metrics["saturation_ratio_percent"]),
        ]
    )
    relative = 100.0 * after_values / before_values
    x_positions = np.arange(len(categories))
    summary_axis.bar(
        x_positions,
        np.full(len(categories), 100.0),
        width=0.58,
        color="#d62728",
        alpha=0.35,
        label="Before R=1 (100%)",
    )
    bars = summary_axis.bar(
        x_positions,
        relative,
        width=0.58,
        color="#1f77b4",
        alpha=0.9,
        label="After R=3",
    )
    for bar, value in zip(bars, relative):
        summary_axis.text(
            bar.get_x() + bar.get_width() / 2.0,
            value + 2.0,
            f"{value:.1f}%",
            ha="center",
            va="bottom",
            fontsize=10,
        )
    summary_axis.set_xticks(x_positions, categories)
    summary_axis.set_ylabel("Relative to original R=1 [%]")
    summary_axis.set_ylim(0.0, 112.0)
    summary_axis.set_title("Remaining Metric Level After Improvement")

    for axis in axes.flat:
        axis.grid(True, alpha=0.25)
        axis.legend(fontsize=9)

    figure.suptitle(
        "LQR Improvement at 4.0 m/s: Steering Weight R=1 vs R=3",
        fontsize=16,
    )
    figure.tight_layout()
    figure.savefig(figure_path, dpi=240)
    plt.close(figure)

    print("=== LQR Before/After Comparison ===")
    print(f"Before completed: {before_metrics['completed']}")
    print(f"After completed: {after_metrics['completed']}")
    print(
        "Lateral RMSE reduction: "
        f"{100.0 * (1.0 - relative[0] / 100.0):.1f}%"
    )
    print(
        "Heading RMSE reduction: "
        f"{100.0 * (1.0 - relative[1] / 100.0):.1f}%"
    )
    print(
        "Steering roughness reduction: "
        f"{100.0 * (1.0 - relative[2] / 100.0):.1f}%"
    )
    print(
        "Saturation ratio: "
        f"{before_metrics['saturation_ratio_percent']:.2f}% -> "
        f"{after_metrics['saturation_ratio_percent']:.2f}%"
    )
    print(f"Metrics saved to: {metrics_path}")
    print(f"Figure saved to: {figure_path}")


if __name__ == "__main__":
    main()
