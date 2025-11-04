"""Data models for fiducial detection."""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .exceptions import InvalidConfigurationError


@dataclass
class DetectorConfig:
    """Configuration for fiducial detection."""

    region_size_mm: float = 8.0
    intensity_threshold: float = 500
    flip_lr: bool = False

    def __post_init__(self):
        """Validate configuration."""
        if self.region_size_mm <= 0:
            raise InvalidConfigurationError("region_size_mm must be positive")


@dataclass
class FiducialRod:
    """Container for detected fiducial rod data."""

    click_point: tuple[float, float, float]  # Initial click position (world coords)
    click_voxel: tuple[int, int, int]  # Initial click position (voxel coords)
    center_points: (
        np.ndarray
    )  # Centers of gravity for each slice - trimmed 80% (Nx3, world coords)
    center_voxels: (
        np.ndarray
    )  # Centers of gravity for each slice - trimmed 80% (Nx3, voxel coords)
    intensities: np.ndarray  # Mean intensities for each slice - trimmed 80%
    line_params: dict  # Line fitting parameters
    bottom_point: tuple[
        float, float, float
    ]  # Bottom endpoint after trimming (world coords, used for registration)
    top_point: tuple[
        float, float, float
    ]  # Top endpoint after trimming (world coords, used for registration)
    true_bottom_point: tuple[
        float, float, float
    ]  # True detected bottom endpoint before trimming (world coords)
    true_top_point: tuple[
        float, float, float
    ]  # True detected top endpoint before trimming (world coords)
    length_mm: float  # Rod length in mm
    rmse_mm: float  # RMSE of points from fitted line in mm

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""

        # Helper function to convert numpy types to Python types
        def convert_numpy_types(obj):
            if isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {k: convert_numpy_types(v) for k, v in obj.items()}
            elif isinstance(obj, (list, tuple)):
                return [convert_numpy_types(v) for v in obj]
            return obj

        return {
            "click_point": list(self.click_point),
            "click_voxel": [int(v) for v in self.click_voxel],  # Convert to Python int
            "center_points": self.center_points.tolist(),
            "center_voxels": self.center_voxels.tolist(),
            "intensities": self.intensities.tolist(),
            "line_params": convert_numpy_types(
                self.line_params
            ),  # Convert nested numpy types
            "bottom_point": list(self.bottom_point),
            "top_point": list(self.top_point),
            "length_mm": float(self.length_mm),
            "rmse_mm": float(self.rmse_mm),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "FiducialRod":
        """Create from dictionary."""
        return cls(
            click_point=tuple(data["click_point"]),
            click_voxel=tuple(data["click_voxel"]),
            center_points=np.array(data["center_points"]),
            center_voxels=np.array(data["center_voxels"]),
            intensities=np.array(data["intensities"]),
            line_params=data["line_params"],
            bottom_point=tuple(data["bottom_point"]),
            top_point=tuple(data["top_point"]),
            length_mm=data["length_mm"],
            rmse_mm=data["rmse_mm"],
        )


@dataclass
class FrameRegistrationResult:
    """Result of stereotactic frame registration."""

    transformation_matrix: np.ndarray  # 4x4 transformation matrix
    fiducial_rods: list[FiducialRod]  # Detected fiducial rods
    rmse: float  # Registration error in mm
    success: bool  # Whether registration succeeded
    message: str  # Status message
    _visualization_transform: Optional[np.ndarray] = field(
        default=None, init=False
    )  # Visualization-safe transform

    @property
    def visualization_transform(self) -> np.ndarray:
        """Get a transformation matrix safe for 3D visualization (det > 0)."""
        if self._visualization_transform is not None:
            return self._visualization_transform

        # Check if the main transform has negative determinant
        det = np.linalg.det(self.transformation_matrix[:3, :3])
        if det < 0:
            # Return identity with just translation for visualization
            viz_transform = np.eye(4)
            viz_transform[:3, 3] = self.transformation_matrix[:3, 3]
            return viz_transform

        return self.transformation_matrix

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "transformation_matrix": self.transformation_matrix.tolist(),
            "fiducial_rods": [rod.to_dict() for rod in self.fiducial_rods],
            "rmse": float(self.rmse),
            "success": self.success,
            "message": self.message,
        }
