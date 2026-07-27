"""Discrete LQR controller for the two-state lateral-error model."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_discrete_are

from models.error_state_model import ErrorState, LinearErrorStateModel


@dataclass(frozen=True)
class LQRSolution:
    """Riccati solution and closed-loop properties at one vehicle speed."""

    gain: np.ndarray
    riccati_matrix: np.ndarray
    closed_loop_eigenvalues: np.ndarray


@dataclass(frozen=True)
class LQRCommand:
    """Steering command split into feedback and feedforward components."""

    steering: float
    feedback: float
    feedforward: float
    unsaturated: float
    saturated: bool


class LQRController:
    """Infinite-horizon discrete LQR with steering saturation."""

    def __init__(
        self,
        model: LinearErrorStateModel,
        q: np.ndarray | None = None,
        r: np.ndarray | None = None,
        max_steering: float = 0.4189,
    ) -> None:
        self.model = model
        self.q = np.diag([10.0, 3.0]) if q is None else np.asarray(q, dtype=float)
        self.r = np.array([[1.0]]) if r is None else np.asarray(r, dtype=float)
        self.max_steering = float(max_steering)
        self._cache: dict[float, LQRSolution] = {}
        self._validate_weights()

    def _validate_weights(self) -> None:
        if self.q.shape != (2, 2):
            raise ValueError("Q must have shape (2, 2)")
        if self.r.shape != (1, 1):
            raise ValueError("R must have shape (1, 1)")
        if not np.allclose(self.q, self.q.T):
            raise ValueError("Q must be symmetric")
        if not np.allclose(self.r, self.r.T):
            raise ValueError("R must be symmetric")
        if np.min(np.linalg.eigvalsh(self.q)) < -1.0e-12:
            raise ValueError("Q must be positive semidefinite")
        if np.min(np.linalg.eigvalsh(self.r)) <= 0.0:
            raise ValueError("R must be positive definite")
        if self.max_steering <= 0.0:
            raise ValueError("max_steering must be positive")

    def solve(self, speed: float) -> LQRSolution:
        """Solve the DARE and return K for delta_feedback = -K*x."""
        speed_key = float(speed)
        if np.isclose(speed_key, 0.0):
            raise ValueError("LQR cannot be designed at zero vehicle speed")
        if speed_key in self._cache:
            return self._cache[speed_key]
        if not self.model.is_controllable(speed_key):
            raise ValueError(f"error-state model is not controllable at v={speed_key}")

        ad, bd, _ = self.model.discrete_matrices(speed_key)
        p = solve_discrete_are(ad, bd, self.q, self.r)
        gain = np.linalg.solve(
            self.r + bd.T @ p @ bd,
            bd.T @ p @ ad,
        )
        closed_loop_eigenvalues = np.linalg.eigvals(ad - bd @ gain)
        solution = LQRSolution(
            gain=gain,
            riccati_matrix=p,
            closed_loop_eigenvalues=closed_loop_eigenvalues,
        )
        self._cache[speed_key] = solution
        return solution

    def command(
        self,
        state: ErrorState,
        speed: float,
        reference_curvature: float = 0.0,
        feedforward_mode: str = "linear",
    ) -> LQRCommand:
        """Return feedforward plus LQR feedback steering."""
        solution = self.solve(speed)
        feedback = -float((solution.gain @ state.as_array()).item())
        if feedforward_mode == "linear":
            feedforward = self.model.linear_curvature_feedforward(
                reference_curvature
            )
        elif feedforward_mode == "geometric":
            feedforward = self.model.geometric_curvature_feedforward(
                reference_curvature
            )
        else:
            raise ValueError(
                "feedforward_mode must be 'linear' or 'geometric'"
            )

        unsaturated = feedforward + feedback
        steering = float(
            np.clip(
                unsaturated,
                -self.max_steering,
                self.max_steering,
            )
        )
        return LQRCommand(
            steering=steering,
            feedback=feedback,
            feedforward=feedforward,
            unsaturated=unsaturated,
            saturated=not np.isclose(steering, unsaturated),
        )
