# Examples

This directory provides guidance on using the Leksell Frame Registration package.

## Interactive GUI (Required)

The Leksell Frame Registration toolbox requires manual seed point placement to locate fiducials. The interactive GUI is the intended workflow for using this package.

### Installation

```bash
# Make sure the package is installed
pip install -e .
```

### Usage

```bash
# Launch the interactive GUI
leksell-gui /path/to/scan.nii.gz

# Or with custom axis
leksell-gui /path/to/scan.nii.gz --axis axial
```

### Workflow

1. Load your CT scan using the command above
2. Click on each of the 6 fiducial rods visible in the scan
3. The detector will automatically track each rod through the volume
4. Review the tracked rods and verify quality (delete and re-click if needed)
5. Click the "Register Frame" button to perform registration to the Leksell frame coordinate system
6. Review the registration RMSE and individual rod errors
7. Click "Save" to export the transformation matrix and results

## Programmatic API

While the `FiducialDetector` class can be used programmatically, it still requires manual seed point coordinates for each fiducial. There is no fully automated detection method. If you need to use the API directly (e.g., for batch processing with known coordinates), refer to the GUI source code at [matplotlib_gui.py](../gui/matplotlib_gui.py) for examples of the API usage.
