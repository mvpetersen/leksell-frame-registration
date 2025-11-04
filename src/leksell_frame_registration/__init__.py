"""Fiducial detection module for stereotactic frame registration.

This module provides tools for detecting fiducial markers in medical images
and registering stereotactic frames.
"""

# Core components
# Algorithms
from .algorithms import RodTracking
from .core import (
    DetectorConfig,
    FiducialDetectionError,
    FiducialRod,
    FrameRegistrationResult,
    InvalidConfigurationError,
    NoFiducialsFoundError,
)

# Main detector
from .core.detector import FiducialDetector

# Registration
from .registration import FrameRegistration

# Utilities
from .utils import (
    calculate_distance_3d,
    log,
    reset_timer,
    voxel_to_world,
    world_to_voxel,
)

# Visualization
from .visualization import Visualizer as FiducialVisualization

# GUI (optional import)
try:
    from .gui import FiducialDetectorGUI
except ImportError:
    FiducialDetectorGUI = None

from ._version import __version__

__all__ = [
    # Core classes
    "FiducialDetector",
    "DetectorConfig",
    "FiducialRod",
    "FrameRegistrationResult",
    # Exceptions
    "FiducialDetectionError",
    "NoFiducialsFoundError",
    "InvalidConfigurationError",
    # Algorithms
    "RodTracking",
    # Registration
    "FrameRegistration",
    # Visualization
    "FiducialVisualization",
    # Utilities
    "voxel_to_world",
    "world_to_voxel",
    "calculate_distance_3d",
    "log",
    "reset_timer",
    # GUI (optional)
    "FiducialDetectorGUI",
]
