"""Coordinate transformation utilities."""


import numpy as np


def voxel_to_world(
    affine: np.ndarray, i: float, j: float, k: float
) -> tuple[float, float, float]:
    """Convert voxel coordinates to world coordinates."""
    voxel_coords = np.array([i, j, k, 1])
    world_coords = affine @ voxel_coords
    return float(world_coords[0]), float(world_coords[1]), float(world_coords[2])


def world_to_voxel(
    affine: np.ndarray, x: float, y: float, z: float
) -> tuple[float, float, float]:
    """Convert world coordinates to voxel coordinates."""
    world_coords = np.array([x, y, z, 1])
    voxel_coords = np.linalg.inv(affine) @ world_coords
    return float(voxel_coords[0]), float(voxel_coords[1]), float(voxel_coords[2])


def calculate_distance_3d(
    p1: tuple[float, float, float], p2: tuple[float, float, float]
) -> float:
    """Calculate Euclidean distance between two 3D points."""
    return np.sqrt(sum((a - b) ** 2 for a, b in zip(p1, p2)))


def project_point_to_line(
    point: np.ndarray, line_point: np.ndarray, line_direction: np.ndarray
) -> np.ndarray:
    """Project a point onto a line in 3D."""
    v = point - line_point
    t = np.dot(v, line_direction)
    return line_point + t * line_direction
