"""Validate the kinematic bicycle model with straight and constant-turn cases."""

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

from models.bicycle_model import BicycleState, KinematicBicycleModel


@dataclass(frozen=True)
class TestCase:
    name: str
    speed: float
    steering_angle: float


def simulate_case(
    model: KinematicBicycleModel,
    case: TestCase,
    duration: float,
) -> np.ndarray:
    """Simulate one constant-input case and return time and state history."""
    step_count = int(round(duration / model.dt))
    rows = np.empty((step_count + 1, 7), dtype=float)
    state = BicycleState()

    for index in range(step_count + 1):
        rows[index] = [
            index * model.dt,
            state.x,
            state.y,
            state.yaw,
            case.speed,
            case.steering_angle,
            model.turning_radius(case.steering_angle),
        ]
        if index < step_count:
            state = model.step(state, case.speed, case.steering_angle)
    return rows


def analytic_final_state(
    model: KinematicBicycleModel,
    case: TestCase,
    duration: float,
) -> np.ndarray:
    """Return the exact constant-input solution for validation."""
    radius = model.turning_radius(case.steering_angle)
    if np.isinf(radius):
        return np.array([case.speed * duration, 0.0, 0.0])

    final_yaw = case.speed / radius * duration
    return np.array(
        [
            radius * np.sin(final_yaw),
            radius * (1.0 - np.cos(final_yaw)),
            final_yaw,
        ]
    )


def save_csv(
    output_path: Path,
    cases: list[TestCase],
    histories: dict[str, np.ndarray],
) -> None:
    """Save all test cases to one long-format CSV file."""
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(
            [
                "case",
                "time_s",
                "x_m",
                "y_m",
                "yaw_rad",
                "speed_mps",
                "steering_angle_rad",
                "theoretical_radius_m",
            ]
        )
        for case in cases:
            for row in histories[case.name]:
                writer.writerow([case.name, *row])


def main() -> None:
    wheelbase = 0.17145 + 0.15875
    dt = 0.01
    duration = 5.0
    model = KinematicBicycleModel(wheelbase=wheelbase, dt=dt)
    cases = [
        TestCase("straight", speed=1.0, steering_angle=0.0),
        TestCase("left_turn", speed=1.0, steering_angle=0.15),
        TestCase("right_turn", speed=1.0, steering_angle=-0.15),
    ]
    histories = {
        case.name: simulate_case(model, case, duration)
        for case in cases
    }

    output_dir = PROJECT_ROOT / "experiments" / "results" / "bicycle_model"
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "bicycle_model_three_cases.csv"
    figure_path = output_dir / "bicycle_model_three_cases.png"
    save_csv(csv_path, cases, histories)

    fig, ax = plt.subplots(figsize=(8, 7), layout="constrained")
    for case in cases:
        history = histories[case.name]
        ax.plot(history[:, 1], history[:, 2], linewidth=2.0, label=case.name)
        ax.scatter(history[0, 1], history[0, 2], marker="o", s=35)
        ax.scatter(history[-1, 1], history[-1, 2], marker="x", s=55)
    ax.set_title("Kinematic bicycle model: three constant-input cases")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.axis("equal")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.savefig(figure_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    print("=== Kinematic Bicycle Model Validation ===")
    print(f"wheelbase: {wheelbase:.4f} m")
    print(f"dt: {dt:.3f} s")
    print(f"duration: {duration:.1f} s")
    maximum_position_error = 0.0
    maximum_yaw_error = 0.0

    for case in cases:
        numerical = histories[case.name][-1, 1:4]
        analytic = analytic_final_state(model, case, duration)
        position_error = float(np.linalg.norm(numerical[:2] - analytic[:2]))
        yaw_error = float(abs(numerical[2] - analytic[2]))
        maximum_position_error = max(maximum_position_error, position_error)
        maximum_yaw_error = max(maximum_yaw_error, yaw_error)
        radius = model.turning_radius(case.steering_angle)
        radius_text = "inf" if np.isinf(radius) else f"{radius:.6f} m"
        print(
            f"{case.name}: radius={radius_text}, "
            f"final=({numerical[0]:.6f}, {numerical[1]:.6f}, "
            f"{numerical[2]:.6f}), "
            f"position_error={position_error:.6f} m, "
            f"yaw_error={yaw_error:.6e} rad"
        )

    tolerance = 0.02
    if maximum_position_error > tolerance:
        raise RuntimeError(
            f"Euler validation failed: position error "
            f"{maximum_position_error:.6f} m > {tolerance:.3f} m"
        )

    print(f"Validation passed: max position error <= {tolerance:.3f} m")
    print(f"CSV saved to: {csv_path}")
    print(f"Figure saved to: {figure_path}")


if __name__ == "__main__":
    main()
