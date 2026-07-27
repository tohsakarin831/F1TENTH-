"""Validate the two-state lateral tracking-error model."""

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

from models.error_state_model import ErrorState, LinearErrorStateModel


@dataclass(frozen=True)
class SimulationCase:
    name: str
    initial_state: ErrorState
    speed: float
    steering_angle: float
    reference_curvature: float
    duration: float


def simulate(
    model: LinearErrorStateModel,
    case: SimulationCase,
) -> tuple[np.ndarray, np.ndarray]:
    steps = int(round(case.duration / model.dt))
    times = np.arange(steps + 1, dtype=float) * model.dt
    states = np.empty((steps + 1, 2), dtype=float)
    state = case.initial_state
    states[0] = state.as_array()

    for index in range(steps):
        state = model.step(
            state=state,
            speed=case.speed,
            steering_angle=case.steering_angle,
            reference_curvature=case.reference_curvature,
        )
        states[index + 1] = state.as_array()

    return times, states


def expected_euler_final(
    model: LinearErrorStateModel,
    case: SimulationCase,
) -> np.ndarray:
    """Closed-form result of the repeated forward-Euler updates."""
    steps = int(round(case.duration / model.dt))
    heading_increment = model.dt * (
        case.speed / model.wheelbase * case.steering_angle
        - case.speed * case.reference_curvature
    )
    heading_final = case.initial_state.heading_error + steps * heading_increment
    lateral_final = (
        case.initial_state.lateral_error
        + model.dt
        * case.speed
        * (
            steps * case.initial_state.heading_error
            + heading_increment * steps * (steps - 1) / 2.0
        )
    )
    return np.array([lateral_final, heading_final], dtype=float)


def save_csv(
    output_path: Path,
    rows: list[dict[str, float | str | bool]],
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "case",
        "speed_mps",
        "steering_rad",
        "reference_curvature_1pm",
        "final_lateral_error_m",
        "expected_lateral_error_m",
        "final_heading_error_rad",
        "expected_heading_error_rad",
        "passed",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_figure(
    output_path: Path,
    simulations: list[tuple[SimulationCase, np.ndarray, np.ndarray]],
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    for case, times, states in simulations:
        axes[0].plot(times, states[:, 0], linewidth=2.0, label=case.name)
        axes[1].plot(times, states[:, 1], linewidth=2.0, label=case.name)

    axes[0].set_ylabel("Lateral error $e_y$ [m]")
    axes[1].set_ylabel("Heading error $e_\\psi$ [rad]")
    axes[1].set_xlabel("Time [s]")
    axes[0].set_title("Linear Error-State Model Validation")

    for axis in axes:
        axis.grid(True, alpha=0.3)
        axis.legend()

    figure.tight_layout()
    figure.savefig(output_path, dpi=220)
    plt.close(figure)


def main() -> None:
    model = LinearErrorStateModel(
        wheelbase=0.3302,
        dt=0.01,
        discretization="euler",
    )

    cases = [
        SimulationCase(
            name="offset_only",
            initial_state=ErrorState(lateral_error=0.5, heading_error=0.0),
            speed=2.0,
            steering_angle=0.0,
            reference_curvature=0.0,
            duration=1.0,
        ),
        SimulationCase(
            name="heading_only",
            initial_state=ErrorState(lateral_error=0.0, heading_error=0.1),
            speed=2.0,
            steering_angle=0.0,
            reference_curvature=0.0,
            duration=1.0,
        ),
        SimulationCase(
            name="steering_input",
            initial_state=ErrorState(lateral_error=0.0, heading_error=0.0),
            speed=2.0,
            steering_angle=0.05,
            reference_curvature=0.0,
            duration=1.0,
        ),
        SimulationCase(
            name="curvature_feedforward",
            initial_state=ErrorState(lateral_error=0.0, heading_error=0.0),
            speed=2.0,
            steering_angle=model.linear_curvature_feedforward(0.2),
            reference_curvature=0.2,
            duration=1.0,
        ),
    ]

    rows: list[dict[str, float | str | bool]] = []
    simulations: list[tuple[SimulationCase, np.ndarray, np.ndarray]] = []

    print("=== Linear Error-State Model Validation ===")
    print(f"wheelbase: {model.wheelbase:.4f} m")
    print(f"dt: {model.dt:.3f} s")
    print(f"discretization: {model.discretization}")

    for case in cases:
        times, states = simulate(model, case)
        expected = expected_euler_final(model, case)
        final_state = states[-1]
        passed = bool(np.allclose(final_state, expected, atol=1.0e-12))
        rows.append(
            {
                "case": case.name,
                "speed_mps": case.speed,
                "steering_rad": case.steering_angle,
                "reference_curvature_1pm": case.reference_curvature,
                "final_lateral_error_m": final_state[0],
                "expected_lateral_error_m": expected[0],
                "final_heading_error_rad": final_state[1],
                "expected_heading_error_rad": expected[1],
                "passed": passed,
            }
        )
        simulations.append((case, times, states))
        print(
            f"{case.name}: final=({final_state[0]:.6f}, "
            f"{final_state[1]:.6f}), expected=({expected[0]:.6f}, "
            f"{expected[1]:.6f}), passed={passed}"
        )

    speed_checks = [0.0, 0.5, 1.0, 2.0, 4.0]
    print("--- Controllability ---")
    for speed in speed_checks:
        rank = model.controllability_rank(speed)
        print(
            f"speed={speed:.1f} m/s: rank={rank}, "
            f"controllable={model.is_controllable(speed)}"
        )

    ad, bd, ed = model.discrete_matrices(speed=2.0)
    print("--- Discrete matrices at v=2.0 m/s ---")
    print("Ad =")
    print(ad)
    print("Bd =")
    print(bd)
    print("Ed =")
    print(ed)

    all_cases_passed = all(bool(row["passed"]) for row in rows)
    moving_speeds_controllable = all(
        model.is_controllable(speed) for speed in speed_checks if speed > 0.0
    )
    stationary_not_controllable = not model.is_controllable(0.0)
    validation_passed = (
        all_cases_passed
        and moving_speeds_controllable
        and stationary_not_controllable
    )

    results_dir = PROJECT_ROOT / "experiments" / "results" / "error_state_model"
    csv_path = results_dir / "error_state_model_validation.csv"
    figure_path = results_dir / "error_state_model_validation.png"
    save_csv(csv_path, rows)
    save_figure(figure_path, simulations)

    print(
        "Validation passed: all cases matched and controllability behavior "
        "was correct"
        if validation_passed
        else "Validation failed"
    )
    print(f"CSV saved to: {csv_path}")
    print(f"Figure saved to: {figure_path}")

    if not validation_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
