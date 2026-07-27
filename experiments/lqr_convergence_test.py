"""Closed-loop convergence experiment for the discrete LQR controller."""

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

from controllers.lqr_controller import LQRController
from models.error_state_model import ErrorState, LinearErrorStateModel


@dataclass(frozen=True)
class Scenario:
    name: str
    initial_state: ErrorState
    speed: float
    reference_curvature: float
    duration: float = 5.0


def run_scenario(
    model: LinearErrorStateModel,
    controller: LQRController,
    scenario: Scenario,
) -> list[dict[str, float | str | bool]]:
    steps = int(round(scenario.duration / model.dt))
    state = scenario.initial_state
    rows: list[dict[str, float | str | bool]] = []

    for step in range(steps + 1):
        command = controller.command(
            state=state,
            speed=scenario.speed,
            reference_curvature=scenario.reference_curvature,
        )
        rows.append(
            {
                "scenario": scenario.name,
                "time_s": step * model.dt,
                "speed_mps": scenario.speed,
                "reference_curvature_1pm": scenario.reference_curvature,
                "lateral_error_m": state.lateral_error,
                "heading_error_rad": state.heading_error,
                "steering_rad": command.steering,
                "feedback_rad": command.feedback,
                "feedforward_rad": command.feedforward,
                "unsaturated_rad": command.unsaturated,
                "saturated": command.saturated,
            }
        )
        if step < steps:
            state = model.step(
                state=state,
                speed=scenario.speed,
                steering_angle=command.steering,
                reference_curvature=scenario.reference_curvature,
            )

    return rows


def first_settling_time(
    rows: list[dict[str, float | str | bool]],
    lateral_tolerance: float = 0.01,
    heading_tolerance: float = 0.01,
) -> float:
    """Return the first time after which both errors remain within limits."""
    inside = np.array(
        [
            abs(float(row["lateral_error_m"])) <= lateral_tolerance
            and abs(float(row["heading_error_rad"])) <= heading_tolerance
            for row in rows
        ],
        dtype=bool,
    )
    remains_inside = np.logical_and.accumulate(inside[::-1])[::-1]
    indices = np.flatnonzero(remains_inside)
    return float(rows[int(indices[0])]["time_s"]) if indices.size else float("nan")


def save_csv(
    output_path: Path,
    rows: list[dict[str, float | str | bool]],
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def save_figure(
    output_path: Path,
    all_rows: dict[str, list[dict[str, float | str | bool]]],
    eigenvalues: np.ndarray,
    max_steering: float,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(2, 2, figsize=(12, 9))

    for name, rows in all_rows.items():
        time = np.array([float(row["time_s"]) for row in rows])
        lateral = np.array([float(row["lateral_error_m"]) for row in rows])
        heading = np.array([float(row["heading_error_rad"]) for row in rows])
        steering = np.array([float(row["steering_rad"]) for row in rows])
        axes[0, 0].plot(time, lateral, linewidth=2.0, label=name)
        axes[0, 1].plot(time, heading, linewidth=2.0, label=name)
        axes[1, 0].plot(time, steering, linewidth=2.0, label=name)

    axes[0, 0].axhline(0.01, color="gray", linestyle="--", linewidth=1.0)
    axes[0, 0].axhline(-0.01, color="gray", linestyle="--", linewidth=1.0)
    axes[0, 1].axhline(0.01, color="gray", linestyle="--", linewidth=1.0)
    axes[0, 1].axhline(-0.01, color="gray", linestyle="--", linewidth=1.0)
    axes[1, 0].axhline(max_steering, color="red", linestyle="--", linewidth=1.0)
    axes[1, 0].axhline(-max_steering, color="red", linestyle="--", linewidth=1.0)

    axes[0, 0].set_title("Lateral Error")
    axes[0, 1].set_title("Heading Error")
    axes[1, 0].set_title("Steering Command")
    axes[0, 0].set_ylabel("$e_y$ [m]")
    axes[0, 1].set_ylabel("$e_\\psi$ [rad]")
    axes[1, 0].set_ylabel("$\\delta$ [rad]")
    axes[1, 0].set_xlabel("Time [s]")

    pole_axis = axes[1, 1]
    angle = np.linspace(0.0, 2.0 * np.pi, 400)
    pole_axis.plot(np.cos(angle), np.sin(angle), "k--", linewidth=1.2)
    pole_axis.scatter(
        eigenvalues.real,
        eigenvalues.imag,
        marker="x",
        s=100,
        linewidths=2.5,
        color="tab:red",
        label="closed-loop poles",
    )
    pole_axis.axhline(0.0, color="gray", linewidth=0.8)
    pole_axis.axvline(0.0, color="gray", linewidth=0.8)
    pole_axis.set_aspect("equal", adjustable="box")
    pole_axis.set_xlim(-1.1, 1.1)
    pole_axis.set_ylim(-1.1, 1.1)
    pole_axis.set_title("Closed-Loop Poles")
    pole_axis.set_xlabel("Real")
    pole_axis.set_ylabel("Imaginary")
    pole_axis.legend()

    for axis in axes.flat[:3]:
        axis.grid(True, alpha=0.3)
        axis.legend()

    figure.suptitle("Discrete LQR Closed-Loop Convergence", fontsize=15)
    figure.tight_layout()
    figure.savefig(output_path, dpi=220)
    plt.close(figure)


def main() -> None:
    model = LinearErrorStateModel(
        wheelbase=0.3302,
        dt=0.01,
        discretization="euler",
    )
    controller = LQRController(
        model=model,
        q=np.diag([10.0, 3.0]),
        r=np.array([[1.0]]),
        max_steering=0.4189,
    )
    scenarios = [
        Scenario(
            name="straight_recovery",
            initial_state=ErrorState(lateral_error=0.5, heading_error=0.2),
            speed=2.0,
            reference_curvature=0.0,
        ),
        Scenario(
            name="curved_recovery",
            initial_state=ErrorState(lateral_error=-0.3, heading_error=0.15),
            speed=2.0,
            reference_curvature=0.2,
        ),
    ]

    solution = controller.solve(speed=2.0)
    max_pole_magnitude = float(np.max(np.abs(solution.closed_loop_eigenvalues)))
    all_rows: dict[str, list[dict[str, float | str | bool]]] = {}
    combined_rows: list[dict[str, float | str | bool]] = []
    all_scenarios_passed = True

    print("=== Discrete LQR Convergence Validation ===")
    print("Q =")
    print(controller.q)
    print("R =")
    print(controller.r)
    print("K =")
    print(solution.gain)
    print(f"closed-loop eigenvalues: {solution.closed_loop_eigenvalues}")
    print(f"maximum pole magnitude: {max_pole_magnitude:.6f}")

    for scenario in scenarios:
        rows = run_scenario(model, controller, scenario)
        all_rows[scenario.name] = rows
        combined_rows.extend(rows)
        final_lateral = abs(float(rows[-1]["lateral_error_m"]))
        final_heading = abs(float(rows[-1]["heading_error_rad"]))
        max_command = max(abs(float(row["steering_rad"])) for row in rows)
        saturation_count = sum(bool(row["saturated"]) for row in rows)
        settling_time = first_settling_time(rows)
        finite = all(
            np.isfinite(float(row[key]))
            for row in rows
            for key in (
                "lateral_error_m",
                "heading_error_rad",
                "steering_rad",
            )
        )
        passed = (
            final_lateral < 0.01
            and final_heading < 0.01
            and max_command <= controller.max_steering + 1.0e-12
            and finite
        )
        all_scenarios_passed = all_scenarios_passed and passed
        print(f"--- {scenario.name} ---")
        print(f"final |lateral error|: {final_lateral:.8f} m")
        print(f"final |heading error|: {final_heading:.8f} rad")
        print(f"settling time: {settling_time:.3f} s")
        print(f"maximum |steering|: {max_command:.6f} rad")
        print(f"saturated samples: {saturation_count}")
        print(f"passed: {passed}")

    poles_stable = max_pole_magnitude < 1.0
    validation_passed = all_scenarios_passed and poles_stable
    output_dir = PROJECT_ROOT / "experiments" / "results" / "lqr"
    csv_path = output_dir / "lqr_convergence.csv"
    figure_path = output_dir / "lqr_convergence.png"
    save_csv(csv_path, combined_rows)
    save_figure(
        figure_path,
        all_rows,
        solution.closed_loop_eigenvalues,
        controller.max_steering,
    )

    print(
        "Validation passed: errors converged, poles are stable, and steering "
        "limits were respected"
        if validation_passed
        else "Validation failed"
    )
    print(f"CSV saved to: {csv_path}")
    print(f"Figure saved to: {figure_path}")

    if not validation_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
