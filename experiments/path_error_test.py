"""Validate signed lateral and heading errors and draw an F1TENTH example."""

from __future__ import annotations

import csv
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.path_errors import PathErrorCalculator, normalize_angle


@dataclass(frozen=True)
class ErrorTestCase:
    name: str
    calculator: PathErrorCalculator
    position: np.ndarray
    vehicle_yaw: float
    expected_lateral_error: float
    expected_heading_error: float


def run_unit_tests() -> list[dict[str, float | str | bool]]:
    """Run deterministic sign, projection and angle-wrapping tests."""
    straight = PathErrorCalculator(
        np.array([[0.0, 0.0], [10.0, 0.0]]),
        closed=False,
    )
    reverse = PathErrorCalculator(
        np.array([[10.0, 0.0], [0.0, 0.0]]),
        closed=False,
    )
    cases = [
        ErrorTestCase(
            "left_of_path",
            straight,
            np.array([3.0, 0.5]),
            0.0,
            0.5,
            0.0,
        ),
        ErrorTestCase(
            "right_of_path",
            straight,
            np.array([3.0, -0.5]),
            0.0,
            -0.5,
            0.0,
        ),
        ErrorTestCase(
            "positive_heading_error",
            straight,
            np.array([3.0, 0.0]),
            0.2,
            0.0,
            0.2,
        ),
        ErrorTestCase(
            "angle_wrap_at_pi",
            reverse,
            np.array([3.0, 0.0]),
            -np.pi + 0.05,
            0.0,
            0.05,
        ),
        ErrorTestCase(
            "projection_clipped_to_endpoint",
            straight,
            np.array([12.0, 1.0]),
            0.0,
            1.0,
            0.0,
        ),
    ]

    tolerance = 1e-9
    rows: list[dict[str, float | str | bool]] = []
    for case in cases:
        result = case.calculator.calculate(case.position, case.vehicle_yaw)
        lateral_ok = abs(result.lateral_error - case.expected_lateral_error) <= tolerance
        heading_ok = abs(
            normalize_angle(result.heading_error - case.expected_heading_error)
        ) <= tolerance
        passed = lateral_ok and heading_ok
        rows.append(
            {
                "case": case.name,
                "expected_lateral_error_m": case.expected_lateral_error,
                "actual_lateral_error_m": result.lateral_error,
                "expected_heading_error_rad": case.expected_heading_error,
                "actual_heading_error_rad": result.heading_error,
                "segment_index": result.segment_index,
                "segment_fraction": result.segment_fraction,
                "passed": passed,
            }
        )
        if not passed:
            raise AssertionError(f"Path-error test failed: {case.name}")
    return rows


def save_test_csv(output_path: Path, rows: list[dict[str, float | str | bool]]) -> None:
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def create_f1tenth_example(output_path: Path) -> dict[str, float]:
    """Create one real-track pose with known left and heading offsets."""
    waypoint_path = PROJECT_ROOT / "examples" / "example_waypoints.csv"
    waypoint_data = np.loadtxt(waypoint_path, delimiter=";", skiprows=3)
    path = waypoint_data[:, 1:3]
    calculator = PathErrorCalculator(path, closed=True)

    chosen_segment = 120
    start = path[chosen_segment]
    end = path[(chosen_segment + 1) % len(path)]
    vector = end - start
    tangent = vector / np.linalg.norm(vector)
    normal_left = np.array([-tangent[1], tangent[0]])
    midpoint = 0.5 * (start + end)
    vehicle_position = midpoint + 0.35 * normal_left
    reference_yaw = float(np.arctan2(tangent[1], tangent[0]))
    vehicle_yaw = normalize_angle(reference_yaw + 0.2)
    result = calculator.calculate(vehicle_position, vehicle_yaw)

    fig, axes = plt.subplots(1, 2, figsize=(13, 6), layout="constrained")
    axes[0].plot(path[:, 0], path[:, 1], color="#777777", linewidth=1.0)
    axes[0].scatter(*vehicle_position, color="#C0504D", s=45, label="vehicle")
    axes[0].scatter(*result.closest_point, color="#2F75B5", s=35, label="projection")
    axes[0].set_title("F1TENTH reference path and selected pose")
    axes[0].set_xlabel("x (m)")
    axes[0].set_ylabel("y (m)")
    axes[0].axis("equal")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    nearby = (np.arange(chosen_segment - 8, chosen_segment + 10) % len(path)).astype(int)
    axes[1].plot(
        path[nearby, 0],
        path[nearby, 1],
        color="#555555",
        linewidth=2.0,
        label="reference path",
    )
    axes[1].scatter(
        *result.closest_point,
        color="#2F75B5",
        s=45,
        label="closest point",
        zorder=4,
    )
    axes[1].scatter(
        *vehicle_position,
        color="#C0504D",
        s=55,
        label="vehicle",
        zorder=4,
    )
    arrow_scale = 0.7
    axes[1].quiver(
        result.closest_point[0],
        result.closest_point[1],
        np.cos(result.reference_yaw),
        np.sin(result.reference_yaw),
        angles="xy",
        scale_units="xy",
        scale=1.0 / arrow_scale,
        color="#70AD47",
        label="path tangent",
    )
    axes[1].quiver(
        vehicle_position[0],
        vehicle_position[1],
        np.cos(vehicle_yaw),
        np.sin(vehicle_yaw),
        angles="xy",
        scale_units="xy",
        scale=1.0 / arrow_scale,
        color="#C0504D",
        label="vehicle heading",
    )
    axes[1].annotate(
        "",
        xy=vehicle_position,
        xytext=result.closest_point,
        arrowprops={"arrowstyle": "<->", "color": "#2F75B5", "linewidth": 2.0},
    )
    axes[1].set_title(
        f"Signed errors: ey={result.lateral_error:.3f} m, "
        f"e_psi={result.heading_error:.3f} rad"
    )
    axes[1].set_xlabel("x (m)")
    axes[1].set_ylabel("y (m)")
    axes[1].axis("equal")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    return {
        "segment_index": float(result.segment_index),
        "lateral_error": result.lateral_error,
        "heading_error": result.heading_error,
        "distance": result.distance,
        "reference_yaw": result.reference_yaw,
        "vehicle_yaw": vehicle_yaw,
    }


def main() -> None:
    output_dir = PROJECT_ROOT / "experiments" / "results" / "path_errors"
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "path_error_unit_tests.csv"
    figure_path = output_dir / "path_error_f1tenth_example.png"

    rows = run_unit_tests()
    save_test_csv(csv_path, rows)
    actual_example = create_f1tenth_example(figure_path)

    print("=== Signed Path Error Validation ===")
    for row in rows:
        print(
            f"{row['case']}: "
            f"ey={row['actual_lateral_error_m']:.6f} m, "
            f"e_psi={row['actual_heading_error_rad']:.6f} rad, "
            f"passed={row['passed']}"
        )
    print("--- F1TENTH path example ---")
    print(f"segment index: {int(actual_example['segment_index'])}")
    print(f"signed lateral error: {actual_example['lateral_error']:.6f} m")
    print(f"heading error: {actual_example['heading_error']:.6f} rad")
    print(f"unsigned distance: {actual_example['distance']:.6f} m")
    print("Validation passed: all unit tests succeeded")
    print(f"CSV saved to: {csv_path}")
    print(f"Figure saved to: {figure_path}")


if __name__ == "__main__":
    main()
