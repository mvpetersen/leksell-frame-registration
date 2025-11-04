"""Custom exceptions for fiducial detection."""


class FiducialDetectionError(Exception):
    """Base exception for fiducial detection errors."""

    pass


class NoFiducialsFoundError(FiducialDetectionError):
    """Raised when no fiducials are detected."""

    pass


class InvalidConfigurationError(FiducialDetectionError):
    """Raised when detector configuration is invalid."""

    pass


class RegistrationError(FiducialDetectionError):
    """Raised when frame registration fails."""

    pass


class AlgorithmError(FiducialDetectionError):
    """Raised when a detection algorithm fails."""

    pass
