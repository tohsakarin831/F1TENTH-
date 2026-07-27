"""Batch-test LQR steering weight R at two high-speed conditions."""

from __future__ import annotations

import csv
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRACK_EXPERIMENT = PROJECT_ROOT / "experiments" / "lqr_track_experiment.py"
OUTPUT_DIR = PROJECT_ROOT / "experiments" / "results" / "lqr_sweep"
SPEEDS = (3.5, 4.0)
R_VALUES = (1.0, 2.0, 3.0, 5.0)


def boolean_value(text: str) -> bool:
    return text.strip().lower() in {"true", "1", "yes"}


def rmse(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(values))))


def run_one(speed: float, r_value: float) -> tuple[dict[str, float | str | bool], str]:
    command = [
        sys.executable,
        str(TRACK_EXPERIMENT),
        "--speed-mode",
        "fixed",
        "--speed",
        str(speed),
        "--r-steering",
        str(r_value),
        "--max-sim-time",
        "180",
    ]
    process = subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    combined_output = process.stdout + process.stderr
    if process.returncode != 0:
        raise RuntimeError(
            f"experiment failed at speed={speed}, R={r_value}\n{combined_output}"
        )

    match = re.search(r"CSV saved to:\s*(.+\.csv)", combined_output)
    if match is None:
        raise RuntimeError(
            f"CSV path was not reported at speed={speed}, R={r_value}"
        )
    source_csv = Path(match.group(1).strip())
    with source_csv.open("r", newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise RuntimeError(f"empty CSV at speed={speed}, R={r_value}")

    time_values = np.array([float(row["sim_time_s"]) for row in rows])
    lateral = np.array([float(row["lateral_error_m"]) for row in rows])
    heading = np.array([float(row["heading_error_rad"]) for row in rows])
    steering = np.array([float(row["steering_angle_rad"]) for row in rows])
    computation = np.array(
        [float(row["controller_computation_ms"]) for row in rows]
    )
    saturation_count = sum(
        boolean_value(row["steering_saturated"]) for row in rows
    )
    collision = boolean_value(rows[-1]["collision"])
    lap_count = int(float(rows[-1]["lap_count"]))
    completed = (not collision) and lap_count >= 2
    steady_mask = time_values >= 5.0
    if not np.any(steady_mask):
        steady_mask = np.ones_like(time_values, dtype=bool)

    result: dict[str, float | str | bool] = {
        "speed_mps": speed,
        "r_steering": r_value,
        "completed": completed,
        "collision": collision,
        "lap_count": lap_count,
        "sim_time_s": float(time_values[-1]),
        "sample_count": len(rows),
        "lateral_rmse_m": rmse(lateral),
        "steady_lateral_rmse_m": rmse(lateral[steady_mask]),
        "max_abs_lateral_error_m": float(np.max(np.abs(lateral))),
        "heading_rmse_rad": rmse(heading),
        "steering_smoothness_rad_per_step": (
            rmse(np.diff(steering)) if steering.size > 1 else 0.0
        ),
        "saturated_samples": saturation_count,
        "saturation_ratio_percent": 100.0 * saturation_count / len(rows),
        "mean_controller_time_ms": float(np.mean(computation)),
        "max_controller_time_ms": float(np.max(computation)),
        "source_csv": str(source_csv),
    }
    return result, combined_output


def save_summary(path: Path, results: list[dict[str, float | str | bool]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)


def save_plot(path: Path, results: list[dict[str, float | str | bool]]) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(12, 9))
    metrics = [
        ("lateral_rmse_m", "Lateral RMSE [m]"),
        ("steady_lateral_rmse_m", "RMSE after 5 s [m]"),
        ("steering_smoothness_rad_per_step", "Steering smoothness [rad/step]"),
        ("saturation_ratio_percent", "Steering saturation [%]"),
    ]

    for speed in SPEEDS:
        subset = [
            row for row in results if np.isclose(float(row["speed_mps"]), speed)
        ]
        subset.sort(key=lambda row: float(row["r_steering"]))
        r_values = np.array([float(row["r_steering"]) for row in subset])
        completed = np.array([bool(row["completed"]) for row in subset])

        for axis, (key, label) in zip(axes.flat, metrics):
            values = np.array([float(row[key]) for row in subset])
            axis.plot(r_values, values, "-o", linewidth=2.0, label=f"{speed:.1f} m/s")
            if np.any(~completed):
                axis.scatter(
                    r_values[~completed],
                    values[~completed],
                    marker="x",
                    s=100,
                    linewidths=2.5,
                    color="red",
                    zorder=5,
                )
            axis.set_xlabel("R steering weight")
            axis.set_ylabel(label)
            axis.grid(True, alpha=0.3)

    for axis in axes.flat:
        axis.legend()
    figure.suptitle(
        "LQR Steering-Weight Sweep (red x = failed run)",
        fontsize=15,
    )
    figure.tight_layout()
    figure.savefig(path, dpi=220)
    plt.close(figure)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results: list[dict[str, float | str | bool]] = []

    print("=== LQR R-Weight Sweep ===", flush=True)
    for speed in SPEEDS:
        for r_value in R_VALUES:
            print(
                f"Running speed={speed:.1f} m/s, R={r_value:.1f} ...",
                flush=True,
            )
            result, output = run_one(speed, r_value)
            results.append(result)

            run_name = (
                f"speed_{speed:.1f}_R_{r_value:.1f}".replace(".", "p")
            )
            log_path = OUTPUT_DIR / f"{run_name}_{timestamp}.log"
            log_path.write_text(output, encoding="utf-8")
            source_csv = Path(str(result["source_csv"]))
            archived_csv = OUTPUT_DIR / f"{run_name}_{timestamp}.csv"
            shutil.copy2(source_csv, archived_csv)

            print(
                f"  completed={result['completed']}, "
                f"collision={result['collision']}, "
                f"RMSE={float(result['lateral_rmse_m']):.6f} m, "
                f"saturation={float(result['saturation_ratio_percent']):.2f}%",
                flush=True,
            )

    summary_path = OUTPUT_DIR / f"lqr_r_sweep_summary_{timestamp}.csv"
    plot_path = OUTPUT_DIR / f"lqr_r_sweep_summary_{timestamp}.png"
    save_summary(summary_path, results)
    save_plot(plot_path, results)

    print("\n=== Sweep Summary ===")
    for result in results:
        print(
            f"v={float(result['speed_mps']):.1f}, "
            f"R={float(result['r_steering']):.1f}, "
            f"completed={result['completed']}, "
            f"collision={result['collision']}, "
            f"lateral_RMSE={float(result['lateral_rmse_m']):.6f}, "
            f"steady_RMSE={float(result['steady_lateral_rmse_m']):.6f}, "
            f"smoothness="
            f"{float(result['steering_smoothness_rad_per_step']):.6f}, "
            f"saturation={float(result['saturation_ratio_percent']):.2f}%"
        )
    print(f"Summary CSV saved to: {summary_path}")
    print(f"Summary figure saved to: {plot_path}")


if __name__ == "__main__":
    main()
