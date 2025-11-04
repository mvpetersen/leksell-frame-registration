"""Visualization components for fiducial detection."""

from .matplotlib_viz import FiducialVisualization
from .matplotlib_viz import (
    FiducialVisualization as Visualizer,
)  # Alias for compatibility

__all__ = ["FiducialVisualization", "Visualizer"]
