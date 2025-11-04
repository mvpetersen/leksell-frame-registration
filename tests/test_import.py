"""Basic import test to ensure package structure is correct."""
import pytest


def test_import_main_package():
    """Test that the main package can be imported."""
    import leksell_frame_registration
    assert leksell_frame_registration.__version__ == "1.0.0"


def test_import_core_components():
    """Test that core components can be imported."""
    from leksell_frame_registration import (
        FiducialDetector,
        DetectorConfig,
        FiducialRod,
        FrameRegistrationResult,
    )
    assert FiducialDetector is not None
    assert DetectorConfig is not None
    assert FiducialRod is not None
    assert FrameRegistrationResult is not None


def test_import_algorithms():
    """Test that algorithms can be imported."""
    from leksell_frame_registration import (
        RodSegmentation,
        RodTracking,
        ConnectedComponentExtractor,
    )
    assert RodSegmentation is not None
    assert RodTracking is not None
    assert ConnectedComponentExtractor is not None


def test_import_exceptions():
    """Test that exceptions can be imported."""
    from leksell_frame_registration import (
        FiducialDetectionError,
        NoFiducialsFoundError,
        InvalidConfigurationError,
    )
    assert FiducialDetectionError is not None
    assert NoFiducialsFoundError is not None
    assert InvalidConfigurationError is not None


def test_import_utils():
    """Test that utilities can be imported."""
    from leksell_frame_registration import (
        voxel_to_world,
        world_to_voxel,
        calculate_distance_3d,
    )
    assert voxel_to_world is not None
    assert world_to_voxel is not None
    assert calculate_distance_3d is not None
