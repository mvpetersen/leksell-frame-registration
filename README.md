# Leksell Frame Registration

A Python package for detecting and registering fiducial markers in CT scans of Leksell stereotactic frames used in neurosurgery.

## Overview

This package provides tools for detecting fiducial rods in medical images and performing frame registration for stereotactic neurosurgery procedures.

## Features

- **Semi-Automated Fiducial Detection**: Click on fiducial rods and let the algorithm track them through the entire volume
- **Frame Registration**: Automatic registration to the Leksell stereotactic frame coordinate system using SVD
- **Interactive GUI**: User-friendly matplotlib-based interface for seed point placement
- **Flexible Configuration**: Configurable detection parameters for different imaging protocols
- **Fast CPU Processing**: Efficient NumPy/SciPy processing with SVD-based registration
- **Export Capabilities**: Save transformation matrices and results in JSON format

## Installation

### Installation from Source

```bash
# Install directly from GitHub
pip install git+https://github.com/mvpetersen/leksell-frame-registration.git

# Or clone and install locally
git clone https://github.com/mvpetersen/leksell-frame-registration.git
cd leksell-frame-registration
pip install .
```

### Development Installation

```bash
# Clone the repository
git clone https://github.com/mvpetersen/leksell-frame-registration.git
cd leksell-frame-registration

# Install in editable mode with uv (recommended)
uv pip install -e .

# Or with pip
pip install -e .

# Install with development dependencies
uv pip install -e ".[dev]"
```

## Quick Start

### Command Line Interface

```bash
# Launch interactive GUI
leksell-gui scan.nii.gz

# With custom parameters
leksell-gui scan.nii.gz --axis axial --threshold 500

# Specify output directory
leksell-gui scan.nii.gz --output-dir /path/to/output
```

### Python API

```python
from leksell_frame_registration import FiducialDetector, DetectorConfig

# Configure detector
config = DetectorConfig(
    intensity_threshold=500,
    region_size_mm=8.0
)

# Create detector
detector = FiducialDetector('scan.nii.gz', config)

# Detect rods from a click point
rod = detector.detect_from_click((100, 150, 80))

# Register to frame (after detecting all 6 rods)
result = detector.register_to_frame('leksell')
if result.success:
    print(f"Registration RMSE: {result.rmse:.2f} mm")

# Save results
detector.save_results('output.json')
```

### Interactive GUI

```python
from leksell_frame_registration.gui import FiducialDetectorGUI
from leksell_frame_registration import DetectorConfig

# Create GUI with custom config
config = DetectorConfig(intensity_threshold=500, region_size_mm=8.0)
gui = FiducialDetectorGUI('scan.nii.gz', config, slice_axis='axial')

# Run interactive detector - click on each of the 6 rods
gui.run()
```

![Leksell Frame Registration GUI](docs/images/leksell-frame-registration.gif)

The GUI workflow:
1. Load your CT scan using the command line
2. Click on each of the 6 fiducial rods visible in the scan
3. The detector automatically tracks each rod through the volume
4. Review the tracked rods and verify quality (delete and re-click if needed)
5. Click the "Register Frame" button to perform SVD-based registration
6. Review the registration RMSE and individual rod errors
7. Click "Save" to export transformation matrix and results to JSON format

## Development Usage with uv

For development environments, you can run the GUI directly using `uv run` without installing it:

```bash
# Run the GUI with uv
uv run leksell-gui /path/to/scan.nii.gz

# Run with custom parameters
uv run leksell-gui /path/to/scan.nii.gz --axis axial --threshold 600

# Run with output directory
uv run leksell-gui /path/to/scan.nii.gz --output-dir /path/to/results
```

This approach is particularly useful when:
- Testing changes during development
- Running from a cloned repository
- Avoiding system-wide installation
- Managing dependencies automatically via pyproject.toml

**Note:** The GUI requires a graphical display environment. In headless environments (e.g., WSL without X server, remote SSH sessions), the CLI will not work as the toolbox requires manual seed point placement through the interactive GUI.

## Architecture

```
leksell_frame_registration/
├── core/                   # Core detection logic
│   ├── detector.py        # Main FiducialDetector class
│   ├── models.py          # Data models
│   └── exceptions.py      # Custom exceptions
├── algorithms/            # Detection algorithms
│   └── tracking.py       # Rod tracking (single algorithm!)
├── registration/         # Frame registration
│   └── frame_registration.py
├── visualization/        # Visualization components
│   └── matplotlib_viz.py
├── gui/                 # GUI implementations
│   ├── matplotlib_gui.py
│   ├── gui_optimized.py
│   └── gui_threaded_fixed.py
├── interfaces/          # External interfaces
│   └── cli.py          # Command-line interface
├── utils/              # Utilities
│   ├── coordinates.py  # Coordinate transformations
│   ├── geometry.py     # Geometric calculations
│   ├── logging.py      # Logging utilities
│   └── io.py          # I/O operations
└── examples/          # Usage documentation
    └── README.md      # GUI workflow guide
```

## Requirements

- Python 3.9+
- NumPy >= 1.21.0
- SciPy >= 1.7.0
- Nibabel >= 3.2.0
- Matplotlib >= 3.4.0
- PyQt5 >= 5.15.0 (for GUI backend)

## Troubleshooting

### No Fiducials Detected
- **Check intensity threshold**: Try adjusting the threshold parameter (default 500 HU) based on your CT scan quality

### Poor Registration RMSE
- **Verify all 6 rods detected**: Registration requires exactly 6 fiducial rods
- **Check rod tracking quality**: Review individual rod RMSE values - high values indicate tracking issues
- **Re-click problematic rods**: Delete and re-detect any rods with high RMSE
- **Adjust region size**: Try increasing region_size_mm parameter for larger search areas

## Citation

If you use this software in your research, please cite:

```bibtex
@software{leksell_frame_registration2025,
  author = {Petersen, Mikkel V.},
  title = {Leksell Frame Registration},
  year = {2025},
  url = {https://github.com/mvpetersen/leksell-frame-registration},
  version = {1.0.0}
}
```

You can also import the citation metadata from [CITATION.cff](CITATION.cff).

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request. For major changes, please open an issue first to discuss what you would like to change.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Authors

- **Mikkel V. Petersen** - *Initial implementation* - [@mvpetersen](https://github.com/mvpetersen)

## Support

For bug reports and feature requests, please use the [GitHub issue tracker](https://github.com/mvpetersen/leksell-frame-registration/issues).
