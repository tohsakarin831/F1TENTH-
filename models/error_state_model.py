"""Linearized lateral-error model for trajectory tracking.

The state is x_e = [e_y, e_psi]^T:
    e_y   : signed lateral error, positive on the path's left side [m]
    e_psi : vehicle yaw minus reference-path yaw [rad]

Under the small-angle assumption:
    e_y_dot   = v * e_psi
    e_psi_dot = v / L * delta - v * kappa_ref
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np


DiscretizationMethod = Literal["euler", "zoh"]


@dataclass(frozen=True)
class ErrorState:
    """Two-state lateral tracking error."""

    lateral_error: float = 0.0
    heading_error: float = 0.0

    def as_array(self) -> np.ndarray:
        return np.array(
            [self.lateral_error, self.heading_error],
            dtype=float,
        )

    @classmethod
    def from_array(cls, values: np.ndarray) -> "ErrorState":
        array = np.asarray(values, dtype=float).reshape(2)
        return cls(
            lateral_error=float(array[0]),
            heading_error=float(array[1]),
        )


class LinearErrorStateModel:
    """Linearized error dynamics derived from the kinematic bicycle model."""

    def __init__(
        self,
        wheelbase: float = 0.3302,
        dt: float = 0.01,
        discretization: DiscretizationMethod = "euler",
    ) -> None:
        if wheelbase <= 0.0:
            raise ValueError("wheelbase must be positive")
        if dt <= 0.0:
            raise ValueError("dt must be positive")
        if discretization not in ("euler", "zoh"):
            raise ValueError("discretization must be 'euler' or 'zoh'")

        self.wheelbase = float(wheelbase)
        self.dt = float(dt)
        self.discretization = discretization

    def continuous_matrices(
        self,
        speed: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return A, B and E for x_dot = A*x + B*delta + E*kappa_ref."""
        v = float(speed)
        a = np.array(
            [
                [0.0, v],
                [0.0, 0.0],
            ],
            dtype=float,
        )
        b = np.array(
            [
                [0.0],
                [v / self.wheelbase],
            ],
            dtype=float,
        )
        e = np.array(
            [
                [0.0],
                [-v],
            ],
            dtype=float,
        )
        return a, b, e

    def discrete_matrices(
        self,
        speed: float,
        method: DiscretizationMethod | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return Ad, Bd and Ed for one sample interval.

        ``euler`` matches the hand derivation used in the project notes.
        ``zoh`` is the exact zero-order-hold result for this two-state model.
        """
        selected_method = self.discretization if method is None else method
        if selected_method not in ("euler", "zoh"):
            raise ValueError("method must be 'euler' or 'zoh'")

        a, b, e = self.continuous_matrices(speed)
        identity = np.eye(2, dtype=float)
        ad = identity + self.dt * a

        if selected_method == "euler":
            bd = self.dt * b
            ed = self.dt * e
        else:
            # A^2 = 0 for this model, so exp(A*dt) = I + A*dt and
            # integral(exp(A*tau), 0..dt) = I*dt + A*dt^2/2.
            integration = self.dt * identity + 0.5 * self.dt**2 * a
            bd = integration @ b
            ed = integration @ e

        return ad, bd, ed

    def step(
        self,
        state: ErrorState,
        speed: float,
        steering_angle: float,
        reference_curvature: float = 0.0,
        method: DiscretizationMethod | None = None,
    ) -> ErrorState:
        """Advance the linear error model by one sample."""
        ad, bd, ed = self.discrete_matrices(speed, method=method)
        next_state = (
            ad @ state.as_array()
            + bd[:, 0] * float(steering_angle)
            + ed[:, 0] * float(reference_curvature)
        )
        return ErrorState.from_array(next_state)

    def controllability_matrix(
        self,
        speed: float,
        method: DiscretizationMethod | None = None,
    ) -> np.ndarray:
        """Return C = [Bd, Ad*Bd] for the two-state discrete system."""
        ad, bd, _ = self.discrete_matrices(speed, method=method)
        return np.column_stack((bd, ad @ bd))

    def controllability_rank(
        self,
        speed: float,
        method: DiscretizationMethod | None = None,
    ) -> int:
        """Return the numerical rank of the controllability matrix."""
        return int(np.linalg.matrix_rank(self.controllability_matrix(speed, method)))

    def is_controllable(
        self,
        speed: float,
        method: DiscretizationMethod | None = None,
    ) -> bool:
        """Return True when both error states are controllable."""
        return self.controllability_rank(speed, method) == 2

    def linear_curvature_feedforward(self, reference_curvature: float) -> float:
        """Return delta_ff = L*kappa used by the small-angle linear model."""
        return self.wheelbase * float(reference_curvature)

    def geometric_curvature_feedforward(self, reference_curvature: float) -> float:
        """Return the bicycle-model feedforward delta_ff = atan(L*kappa)."""
        return float(np.arctan(self.wheelbase * float(reference_curvature)))
