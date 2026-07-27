"""Signed path-tracking errors for a planar vehicle."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def normalize_angle(angle: float) -> float:
    """Wrap an angle to [-pi, pi]."""
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


@dataclass(frozen=True)
class PathErrorResult:
    """Geometric relationship between a vehicle pose and a reference path."""

    lateral_error: float
    heading_error: float
    closest_point: np.ndarray
    reference_yaw: float
    segment_index: int
    segment_fraction: float
    distance: float


class PathErrorCalculator:
    """Project a vehicle position onto a polyline and calculate signed errors."""

    def __init__(self, waypoints: np.ndarray, closed: bool = True) -> None:
        points = np.asarray(waypoints, dtype=float)
        if points.ndim != 2 or points.shape[1] != 2:
            raise ValueError("waypoints must have shape (N, 2)")
        if points.shape[0] < 2:
            raise ValueError("at least two waypoints are required")

        self.waypoints = points
        self.closed = bool(closed)
        if self.closed:
            starts = points
            ends = np.roll(points, -1, axis=0)
            original_indices = np.arange(points.shape[0])
        else:
            starts = points[:-1]
            ends = points[1:]
            original_indices = np.arange(points.shape[0] - 1)

        vectors = ends - starts
        lengths_squared = np.einsum("ij,ij->i", vectors, vectors)
        valid = lengths_squared > 1e-12
        if not np.any(valid):
            raise ValueError("the path does not contain a valid segment")

        self._starts = starts[valid]
        self._vectors = vectors[valid]
        self._lengths_squared = lengths_squared[valid]
        self._segment_indices = original_indices[valid]

    def calculate(self, position: np.ndarray, vehicle_yaw: float) -> PathErrorResult:
        """Calculate signed lateral error and wrapped heading error."""
        point = np.asarray(position, dtype=float)
        if point.shape != (2,):
            raise ValueError("position must have shape (2,)")

        relative = point - self._starts
        fractions = np.einsum("ij,ij->i", relative, self._vectors)
        fractions = np.clip(fractions / self._lengths_squared, 0.0, 1.0)
        projections = self._starts + fractions[:, None] * self._vectors
        offsets = point - projections
        distances_squared = np.einsum("ij,ij->i", offsets, offsets)
        local_index = int(np.argmin(distances_squared))

        vector = self._vectors[local_index]
        tangent = vector / np.linalg.norm(vector)
        offset = offsets[local_index]
        lateral_error = tangent[0] * offset[1] - tangent[1] * offset[0]
        reference_yaw = float(np.arctan2(tangent[1], tangent[0]))
        heading_error = normalize_angle(vehicle_yaw - reference_yaw)

        return PathErrorResult(
            lateral_error=float(lateral_error),
            heading_error=heading_error,
            closest_point=projections[local_index].copy(),
            reference_yaw=reference_yaw,
            segment_index=int(self._segment_indices[local_index]),
            segment_fraction=float(fractions[local_index]),
            distance=float(np.sqrt(distances_squared[local_index])),
        )
