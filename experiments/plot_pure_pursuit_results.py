"""Plot Pure Pursuit parameter-sweep results from recorded CSV files."""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


FILE_PATTERN = re.compile(
    r"pure_pursuit_tlad_(?P<tlad_integer>\d+)p(?P<tlad_decimal>\d+)_"
    r"vgain_(?P<vgain_integer>\d+)p(?P<vgain_decimal>\d+)_"
    r"(?P<timestamp>\d{8}_\d{6})\.csv"
)


@dataclass(frozen=True)
class RunMetadata:
    """Parameters encoded in one experiment CSV file name."""

    tlad: float
    vgain: float
    timestamp: str


def _decimal_value(integer: str, decimal: str) -> float:
    return float(f"{integer}.{decimal}")


def parse_metadata(path: Path) -> RunMetadata:
    """Read tlad, vgain and timestamp from a CSV file name."""
    match = FILE_PATTERN.fullmatch(path.name)
    if match is None:
        raise ValueError(f"Unsupported CSV name: {path.name}")
    return RunMetadata(
        tlad=_decimal_value(
            match.group("tlad_integer"), match.group("tlad_decimal")
        ),
        vgain=_decimal_value(
            match.group("vgain_integer"), match.group("vgain_decimal")
        ),
        timestamp=match.group("timestamp"),
    )


def select_latest_csvs(
    results_dir: Path,
    mode: str,
    fixed_tlad: float,
    fixed_vgain: float,
) -> dict[float, tuple[Path, RunMetadata]]:
    """Select the newest run for every value of the swept parameter."""
    selected: dict[float, tuple[Path, RunMetadata]] = {}
    for path in sorted(results_dir.glob("pure_pursuit_tlad_*_vgain_*.csv")):
        try:
            metadata = parse_metadata(path)
        except ValueError:
            continue

        if mode == "tlad":
            if not np.isclose(metadata.vgain, fixed_vgain, atol=5e-4):
                continue
            varying_value = metadata.tlad
        else:
            if not np.isclose(metadata.tlad, fixed_tlad, atol=5e-4):
                continue
            varying_value = metadata.vgain

        previous = selected.get(varying_value)
        if previous is None or metadata.timestamp > previous[1].timestamp:
            selected[varying_value] = (path, metadata)

    return dict(sorted(selected.items()))


def load_run(path: Path) -> np.ndarray:
    """Load one recorded run and validate the required columns."""
    data = np.genfromtxt(path, delimiter=",", names=True)
    required = {
        "sim_time_s",
        "x_m",
        "y_m",
        "steering_angle_rad",
        "lateral_error_m",
        "collision",
        "lap_count",
    }
    missing = required.difference(data.dtype.names or ())
    if missing:
        raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")
    return np.atleast_1d(data)


def calculate_metrics(data: np.ndarray) -> dict[str, float | bool]:
    """Calculate summary metrics from one run."""
    errors = data["lateral_error_m"]
    steering_changes = np.diff(data["steering_angle_rad"])
    collided = bool(data["collision"][-1])
    completed = (not collided) and int(data["lap_count"][-1]) >= 2
    return {
        "completed": completed,
        "collided": collided,
        "sim_time": float(data["sim_time_s"][-1]),
        "rmse": float(np.sqrt(np.mean(np.square(errors)))),
        "max_error": float(np.max(errors)),
        "smoothness": (
            float(np.sqrt(np.mean(np.square(steering_changes))))
            if steering_changes.size
            else 0.0
        ),
    }


def save_figure(fig: plt.Figure, path: Path) -> None:
    """Save and close a Matplotlib figure."""
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def parameter_text(mode: str, value: float) -> str:
    name = "tlad" if mode == "tlad" else "vgain"
    return f"{name}={value:g}"


def plot_metric(
    values: list[float],
    metrics: dict[float, dict[str, float | bool]],
    key: str,
    title: str,
    ylabel: str,
    xlabel: str,
    output_path: Path,
) -> None:
    """Plot completed runs as a line and failed runs as red crosses."""
    completed_values = [value for value in values if metrics[value]["completed"]]
    failed_values = [value for value in values if not metrics[value]["completed"]]

    fig, ax = plt.subplots(figsize=(7.5, 4.8), layout="constrained")
    if completed_values:
        ax.plot(
            completed_values,
            [float(metrics[value][key]) for value in completed_values],
            "o-",
            color="#2F75B5",
            linewidth=1.6,
            label="completed",
        )
    if failed_values:
        ax.scatter(
            failed_values,
            [float(metrics[value][key]) for value in failed_values],
            color="#C0504D",
            marker="x",
            s=65,
            linewidths=2,
            label="failed/collision",
            zorder=3,
        )
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    ax.legend()
    save_figure(fig, output_path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create tlad or vgain comparison plots from Pure Pursuit CSVs."
    )
    script_dir = Path(__file__).resolve().parent
    parser.add_argument("--mode", choices=("tlad", "vgain"), default="vgain")
    parser.add_argument("--fixed-tlad", type=float, default=0.8)
    parser.add_argument("--fixed-vgain", type=float, default=1.375)
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=script_dir / "results",
        help="Directory containing recorded CSV files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory; default is results/plots/<mode>.",
    )
    args = parser.parse_args()

    output_dir = args.output_dir or args.results_dir / "plots" / args.mode
    output_dir.mkdir(parents=True, exist_ok=True)

    selected = select_latest_csvs(
        args.results_dir,
        args.mode,
        args.fixed_tlad,
        args.fixed_vgain,
    )
    if not selected:
        fixed_text = (
            f"vgain={args.fixed_vgain:g}"
            if args.mode == "tlad"
            else f"tlad={args.fixed_tlad:g}"
        )
        raise SystemExit(
            f"No new-format CSVs found for mode={args.mode}, {fixed_text}."
        )

    runs = {value: load_run(item[0]) for value, item in selected.items()}
    metrics = {value: calculate_metrics(data) for value, data in runs.items()}
    values = list(runs)

    reference_path = script_dir.parent / "examples" / "example_waypoints.csv"
    reference = np.loadtxt(reference_path, delimiter=";", skiprows=3)
    xlabel = "tlad (m)" if args.mode == "tlad" else "vgain"
    fixed_label = (
        f"fixed vgain={args.fixed_vgain:g}"
        if args.mode == "tlad"
        else f"fixed tlad={args.fixed_tlad:g} m"
    )

    fig, ax = plt.subplots(figsize=(8, 7), layout="constrained")
    ax.plot(reference[:, 1], reference[:, 2], "k--", linewidth=1.4, label="reference")
    for value, data in runs.items():
        status = "complete" if metrics[value]["completed"] else "failed"
        line_style = "-" if metrics[value]["completed"] else "--"
        ax.plot(
            data["x_m"],
            data["y_m"],
            line_style,
            linewidth=1.4,
            label=f"{parameter_text(args.mode, value)} ({status})",
        )
    ax.set_title(f"Pure Pursuit trajectory comparison ({fixed_label})")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.axis("equal")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, ncol=2)
    save_figure(fig, output_dir / f"{args.mode}_trajectory_comparison.png")

    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    for value, data in runs.items():
        ax.plot(
            data["sim_time_s"],
            data["lateral_error_m"],
            linewidth=1.2,
            label=parameter_text(args.mode, value),
        )
    ax.set_title(f"Lateral error comparison ({fixed_label})")
    ax.set_xlabel("Simulation time (s)")
    ax.set_ylabel("Lateral error (m)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    save_figure(fig, output_dir / f"{args.mode}_lateral_error_comparison.png")

    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    for value, data in runs.items():
        ax.plot(
            data["sim_time_s"],
            data["steering_angle_rad"],
            linewidth=1.2,
            label=parameter_text(args.mode, value),
        )
    ax.set_title(f"Steering command comparison ({fixed_label})")
    ax.set_xlabel("Simulation time (s)")
    ax.set_ylabel("Steering angle (rad)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    save_figure(fig, output_dir / f"{args.mode}_steering_comparison.png")

    plot_metric(
        values,
        metrics,
        "rmse",
        f"Lateral RMSE versus {args.mode}",
        "Lateral RMSE (m)",
        xlabel,
        output_dir / f"{args.mode}_rmse_comparison.png",
    )
    plot_metric(
        values,
        metrics,
        "sim_time",
        f"Simulation time versus {args.mode}",
        "Simulation time (s)",
        xlabel,
        output_dir / f"{args.mode}_sim_time_comparison.png",
    )
    plot_metric(
        values,
        metrics,
        "smoothness",
        f"Steering smoothness versus {args.mode}",
        "Steering smoothness (rad/step)",
        xlabel,
        output_dir / f"{args.mode}_smoothness_comparison.png",
    )

    print(f"Selected latest CSVs for mode={args.mode} ({fixed_label}):")
    for value, (path, metadata) in selected.items():
        item = metrics[value]
        print(
            f"  tlad={metadata.tlad:.3f}, vgain={metadata.vgain:.3f}: "
            f"{path.name} | completed={item['completed']} | "
            f"RMSE={item['rmse']:.6f} m | "
            f"max={item['max_error']:.6f} m | "
            f"smoothness={item['smoothness']:.6f} rad/step"
        )
    print(f"Plots saved to: {output_dir}")


if __name__ == "__main__":
    main()