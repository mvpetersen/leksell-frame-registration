"""Logging utilities for fiducial detection."""

import time
from datetime import datetime
from typing import Optional

# Global start time for relative timestamps
_start_time: Optional[float] = None


def reset_timer():
    """Reset the global timer."""
    global _start_time
    _start_time = time.time()


def get_timestamp() -> str:
    """Get formatted timestamp with elapsed time."""
    global _start_time

    if _start_time is None:
        _start_time = time.time()

    current_time = time.time()
    elapsed = current_time - _start_time

    # Format: [HH:MM:SS.mmm +X.XXXs]
    now = datetime.now()
    timestamp = now.strftime("%H:%M:%S.%f")[:-3]  # Millisecond precision

    return f"[{timestamp} +{elapsed:6.3f}s]"


def log(module: str, message: str):
    """Print a timestamped log message."""
    print(f"{get_timestamp()} [{module}] {message}")
