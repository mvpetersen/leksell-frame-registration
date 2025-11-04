"""Geometric calculation utilities."""


import numpy as np


def calculate_line_rmse(
    points: np.ndarray, line_point: np.ndarray, line_direction: np.ndarray
) -> float:
    """Calculate RMSE of points from a line (vectorized)."""
    # Vectorized distance calculation
    v = points - line_point  # Nx3
    # Project onto line direction
    projections = np.dot(v, line_direction)  # N
    # Calculate perpendicular components
    perpendicular = v - projections[:, np.newaxis] * line_direction  # Nx3
    # Calculate distances
    distances = np.linalg.norm(perpendicular, axis=1)  # N
    return np.sqrt(np.mean(np.square(distances)))


def calculate_line_deviation_stats(
    points: np.ndarray, line_point: np.ndarray, line_direction: np.ndarray
) -> dict:
    """
    Calculate detailed statistics about point deviation from a fitted line.

    Args:
        points: Nx3 array of 3D points
        line_point: A point on the line
        line_direction: Unit direction vector of the line

    Returns:
        Dictionary with RMSE, max, min, percentiles, etc.
    """
    # Vectorized distance calculation
    v = points - line_point  # Nx3
    # Project onto line direction
    projections = np.dot(v, line_direction)  # N
    # Calculate perpendicular components
    perpendicular = v - projections[:, np.newaxis] * line_direction  # Nx3
    # Calculate distances
    distances = np.linalg.norm(perpendicular, axis=1)  # N

    return {
        "rmse": np.sqrt(np.mean(np.square(distances))),
        "mean": np.mean(distances),
        "std": np.std(distances),
        "min": np.min(distances),
        "max": np.max(distances),
        "median": np.median(distances),
        "p25": np.percentile(distances, 25),
        "p75": np.percentile(distances, 75),
        "p95": np.percentile(distances, 95),
    }
