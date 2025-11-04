# Leksell Frame Registration - User Guide

## Overview

This tool performs semi-automated fiducial-based registration of CT scans acquired with a Leksell stereotactic frame. It computes the rigid transformation (rotation + translation) from NIfTI world coordinates to Leksell frame space using SVD-based point cloud registration.

**Method**: User provides seed points on 6 fiducial rods → automatic sub-voxel tracking → SVD registration → 4×4 homogeneous transformation matrix.

**Accuracy**: Typical registration RMSE < 1.0 mm with individual rod tracking precision < 0.2 mm.

## Installation

Clone and install from GitHub:

```bash
git clone https://github.com/mvpetersen/leksell-frame-registration.git
cd leksell-frame-registration
pip install -e .
```

Using `uv` (recommended):

```bash
uv pip install -e .
```

**Requirements**: Python ≥3.9, NumPy, SciPy, NiBabel, Matplotlib, PyQt5

## Usage

Launch the interactive GUI:

```bash
leksell-gui /path/to/scan.nii.gz

# Or with uv
uv run leksell-gui /path/to/scan.nii.gz
```

### Workflow

![Leksell Frame Registration Workflow](images/leksell-frame-registration.gif)

1. **Seed point placement**: Click once on each of the 6 fiducial rods visible in the CT scan
   - Rods are automatically tracked through all slices using adaptive 2D center-of-mass tracking
   - Achieves sub-voxel precision (~0.1 mm RMSE per rod)

2. **Quality review**: Inspect tracked rods in the 3D viewer
   - Check individual rod RMSE values (should be < 0.3 mm)
   - Delete and re-detect problematic rods if needed

3. **Registration**: Click "Register Frame" to compute the transformation
   - Uses SVD to fit rigid transformation from ~180-200 point correspondences
   - Deterministic algorithm (no RANSAC randomness)

4. **Export**: Save transformation matrix and detection results to JSON

## Output Files

Results are saved to `<scan_directory>/sframe/`:

### 1. Fiducial Detection (`frame_fiducials_YYYYMMDD_HHMMSS.json`)

Contains tracked rod data:
- Center points along each rod (NIfTI world coordinates)
- Geometric parameters (endpoints, length, direction)
- Quality metrics (per-rod RMSE, intensity profiles)

### 2. Registration Results (`frame_registration_YYYYMMDD_HHMMSS.json`)

Contains the transformation matrix and registration quality metrics:

```json
{
  "transformation_matrix": [
    [R11, R12, R13, tx],
    [R21, R22, R23, ty],
    [R31, R32, R33, tz],
    [0.0, 0.0, 0.0, 1.0]
  ],
  "rmse": 0.85,
  "individual_errors": [0.72, 0.89, 0.95, 0.81, 0.78, 0.92],
  "success": true
}
```

**Coordinate Systems**:
- **NIfTI**: Units in mm, orientation from affine matrix (e.g., RAS, LPS)
- **Leksell Frame**: X (right→left), Y (posterior→anterior), Z (superior→inferior), range 0-200 mm

## Using the Transformation Matrix

The output transformation matrix `T` converts points from **CT→Frame** space:

```
P_frame = T × P_nifti
```

However, for **surgical targeting data**, you typically need the inverse transformation (**Frame→CT**):

**Typical workflow**:
1. Plan surgical target in Leksell frame coordinates (e.g., from atlas or anatomical landmarks)
2. Convert Frame→CT using `T_frame_to_ct = inv(T)`
3. Use existing CT→T1 registration to visualize target in native MRI space
4. Chain transformations for atlas-based planning: Frame→CT→T1→Template

## Quality Metrics

**Target values**:
- Overall registration RMSE: < 1.0 mm (excellent), < 2.0 mm (acceptable)
- Individual rod tracking RMSE: < 0.3 mm
- All 6 rods successfully detected

**Common issues**:
- High individual rod error (> 0.3 mm): Poor seed point placement or tracking failure → re-detect
- High overall RMSE (> 2.0 mm): Incorrect rod correspondence or multiple tracking failures → review 3D visualization
- CT scan requirements: Slice thickness ≤ 1 mm recommended; fiducial markers must have intensity > 500 HU

**Parameters**:
- `intensity_threshold`: Minimum HU for fiducial voxels (default: 500, range: 400-700)
- `region_size_mm`: Initial search radius (default: 8 mm, range: 5-10 mm)

## Algorithm Overview

The tool uses a three-stage pipeline:

1. **Adaptive 2D Tracking**:
   - Slice-by-slice center-of-mass computation with intensity weighting
   - Dynamic search radius (3 mm for vertical rods, 8 mm for oblique)
   - Intensity-based endpoint detection with relaxed thresholds
   - Middle 80% of tracked points used (10% trimmed from each end)

2. **SVD Registration (Horn's Method)**:
   - Samples 40 points per oblique rod, 20 per vertical rod (~180-200 total)
   - Rigid transformation via closed-form SVD solution
   - Deterministic (no randomness, reproducible results)

3. **Quality Assessment**:
   - Overall RMSE from transformed point cloud
   - Individual rod errors for quality control
   - Automatic validation of correspondence quality

**See [TECHNICAL_WORKFLOW.md](TECHNICAL_WORKFLOW.md) for detailed algorithm documentation.**

---

## Quick Reference

| Command | Description |
|---------|-------------|
| `git clone https://github.com/mvpetersen/leksell-frame-registration.git` | Clone repository |
| `pip install -e .` | Install package |
| `leksell-gui scan.nii.gz` | Launch GUI |
| `uv run leksell-gui scan.nii.gz` | Run with uv |

**Output**: `<scan_dir>/sframe/frame_registration_*.json` contains 4×4 transformation matrix

**Target accuracy**: Registration RMSE < 1.0 mm, tracking RMSE < 0.3 mm per rod

**Processing time**: ~1-2 minutes per scan (including manual seed point placement)
