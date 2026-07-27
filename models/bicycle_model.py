"""Kinematic bicycle model used by the trajectory-tracking experiments."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BicycleState:
    """Planar vehicle state measured at the rear-axle center."""

    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0

    def as_array(self) -> np.ndarray:
        return np.array([self.x, self.y, self.yaw], dtype=float)


class KinematicBicycleModel:
    """Rear-axle kinematic bicycle model with forward-Euler integration."""

    def __init__(self, wheelbase: float = 0.3302, dt: float = 0.01) -> None:
        if wheelbase <= 0.0:
            raise ValueError("wheelbase must be positive")
        if dt <= 0.0:
            raise ValueError("dt must be positive")
        self.wheelbase = float(wheelbase)
        self.dt = float(dt)

    def derivative(
        self,
        state: BicycleState,
        speed: float,
        steering_angle: float,
    ) -> np.ndarray:
        """Return [x_dot, y_dot, yaw_dot] for the current state and input."""
        return np.array(
            [
                speed * np.cos(state.yaw),
                speed * np.sin(state.yaw),
                speed / self.wheelbase * np.tan(steering_angle),
            ],
            dtype=float,
        )

    def step(
        self,
        state: BicycleState,
        speed: float,
        steering_angle: float,
    ) -> BicycleState:
        """Advance the model by one time step using forward Euler."""
        next_state = state.as_array() + self.dt * self.derivative(
            state,
            speed,
            steering_angle,
        )
        return BicycleState(
            x=float(next_state[0]),
            y=float(next_state[1]),
            yaw=float(next_state[2]),
        )

    def turning_radius(self, steering_angle: float) -> float:
        """Return signed radius; straight driving returns positive infinity."""
        tangent = np.tan(steering_angle)
        if np.isclose(tangent, 0.0):
            return float("inf")
        return float(self.wheelbase / tangent)
