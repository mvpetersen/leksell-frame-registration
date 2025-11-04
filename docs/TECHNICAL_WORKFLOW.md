# Leksell Frame Registration - Technical Workflow

## Overview

The Leksell Frame Registration toolbox performs semi-automated detection and registration of fiducial markers in CT scans acquired with a Leksell stereotactic frame. The primary goal is to compute the transformation matrix between the CT scan coordinate system (NIfTI world coordinates) and the stereotactic frame coordinate system.

**Key Concept**: The workflow is **semi-automated** - it requires the user to:
1. Manually place seed points on each of the 6 fiducial rods
2. The algorithm automatically tracks each rod through the entire volume
3. Manually trigger the registration by clicking the "Register Frame" button

## Input Requirements

### CT Scan Requirements
- **Format**: NIfTI (.nii or .nii.gz)
- **Modality**: CT scan with Leksell stereotactic frame
- **Quality**:
  - Slice thickness: ≤ 1mm recommended for best accuracy
  - Field of view: Must include all 6 fiducial rods
  - Intensity: Fiducial markers should appear as high-intensity structures (typically > 500 HU)

### Frame Configuration
- Currently supports the **Leksell stereotactic frame** with 6 fiducial rods:
  - 3 rods on the left side (posterior vertical, oblique, anterior vertical)
  - 3 rods on the right side (posterior vertical, oblique, anterior vertical)

## Workflow Overview

```
1. Load CT Scan
   ↓
2. User Clicks on Fiducial (Seed Point)
   ↓
3. Adaptive Rod Tracking Algorithm (Automatic)
   ↓
4. Repeat Steps 2-3 for All 6 Rods
   ↓
5. User Clicks "Register Frame" Button
   ↓
6. Frame Registration Algorithm (SVD)
   ↓
7. Export Transformation Matrix
```

## Detailed Step-by-Step Workflow

### Step 1: CT Scan Loading

The toolbox loads the NIfTI file and extracts:
- **3D Volume Data**: The CT intensity values
- **Affine Matrix**: The 4×4 transformation from voxel coordinates to world coordinates (mm)
- **Anatomical Orientation**: Automatically determined from the affine matrix to identify superior-inferior, anterior-posterior, and left-right axes

### Step 2: Manual Seed Point Placement

The user views the CT scan in a 2D slice viewer and manually clicks on each visible fiducial rod:
- Click anywhere on the rod (preferably near the center)
- The algorithm only needs a single click per rod
- All 6 rods must be identified for successful registration

**Technical Details**:
- Click position is recorded in both voxel coordinates and world coordinates
- The slice axis (axial/sagittal/coronal) determines the tracking direction

### Step 3: Adaptive Rod Tracking Algorithm

This is the core detection algorithm that automatically tracks each rod through the entire volume.

#### Algorithm Overview

**Tracking Strategy**: Slice-by-slice 2D center-of-mass tracking
- Starting from the seed point slice, track in both forward and backward directions
- In each slice, extract a 2D region around the previous position
- Compute 2D center of mass of high-intensity voxels in that slice
- Continue until intensity drops below threshold or edge of volume reached

#### Sub-voxel Precision

The algorithm achieves **sub-voxel precision** (typically < 0.1mm RMSE) by:
1. Using intensity-weighted center of mass calculation
2. Working with fractional voxel coordinates
3. Converting to world coordinates for registration

#### Adaptive Search Radius

The algorithm dynamically adjusts search radius based on detected rod orientation:

```
After tracking 10 slices:
  Calculate trajectory direction vector

  If |z-component| > 0.9:
    → VERTICAL rod detected
    → Use 3mm search radius
  Else:
    → OBLIQUE rod detected
    → Use 8mm search radius
```

**Rationale**: Vertical rods require smaller search radius (minimal in-plane motion), while oblique rods need larger radius to handle significant in-plane displacement between slices.

#### Intensity-Based Endpoint Detection

The algorithm automatically stops tracking when:
1. **Intensity drop-off**: Mean intensity drops below 30% of baseline
2. **Consecutive failures**: Cannot find high-intensity region for 3 consecutive slices
3. **Volume boundary**: Reaches the edge of the imaging volume

#### Relaxed Threshold at Endpoints

Near rod endpoints, the algorithm uses:
- **50% of nominal threshold** (250 HU instead of 500 HU)
- **Minimum 3 voxels** instead of 5 voxels

This captures lower-intensity rod tips while preventing false detections.

#### Tracked Points Processing

After tracking completes:
1. **Sort** points by slice index
2. **Trim** 10% from each end → use middle 80% for registration
3. **Compute** rod length and RMSE

**Trimming Rationale**: Endpoints tracking can be affected by other rods. Using the middle 80% improves registration accuracy.

### Step 4: Rod Characterization

For each detected rod, the algorithm computes:

#### Geometric Properties
- **Bottom Point** (superior endpoint, after trimming)
- **Top Point** (inferior endpoint, after trimming)
- **Length**: Euclidean distance between endpoints
- **Direction Vector**: Normalized unit vector from bottom to top

#### Quality Metrics
- **RMSE**: Root mean square error of tracked points from fitted line
  - Typical values: 0.05 - 0.15 mm for high-quality tracking
  - Values > 0.3 mm may indicate tracking issues
- **Number of Points**: Total tracked points after trimming
- **Intensity Profile**: Mean intensity along the rod

### Step 5: Triggering Registration

After all 6 rods have been successfully tracked, the user must **manually trigger registration** by clicking the **"Register Frame"** button in the GUI.

**Requirements**:
- All 6 rods detected 
- Each rod should have acceptable tracking quality (RMSE < 0.3 mm)

**Note**: Registration is NOT performed automatically after tracking the 6th rod. This allows the user to:
- Review all tracked rods visually
- Delete and re-detect any problematic rods
- Verify rod quality before computing the transformation

### Step 6: Frame Registration (SVD-Based)

When the user clicks "Register Frame", the registration algorithm is executed using **Singular Value Decomposition (SVD)**.

#### Algorithm: SVD-Based Point Cloud Registration (Kabsch Algorithm)

The registration uses SVD for optimal rigid transformation estimation:

```
Input:
  - Detected rod points (in CT/NIfTI world coordinates)
  - Reference frame fiducials (in frame coordinate system)

1. Establish Correspondences
   → Match detected rods to frame fiducials based on:
     - Spatial position (left/right side)
     - Orientation (vertical vs oblique)
     - Anatomical location (anterior/posterior)

2. Extract Point Pairs
   → For each rod correspondence:
     - Sample 40 points along oblique rods (critical for rotation)
     - Sample 20 points along vertical rods
     - Map to proportional positions on reference rod (15-85% range)

3. Compute Centroids
   → Center_detected = mean(detected_points)
   → Center_frame = mean(frame_points)

4. Compute Cross-Covariance Matrix
   → H = Σᵢ (detected_points[i] - Center_detected) × (frame_points[i] - Center_frame)ᵀ

5. SVD Decomposition
   → H = U Σ Vᵀ

6. Compute Rotation
   → R = V·Uᵀ
   → If det(R) = -1: negate last column of V and recompute

7. Compute Translation
   → t = Center_frame - R × Center_detected

8. Build 4×4 Transformation Matrix
   → T = | R  t |
        | 0  1 |
```

#### Point Sampling Strategy

**Why use multiple points per rod?**
- Each rod correspondence provides 40 or 20 point pairs (not just endpoints)
- Total: typically 180-200 point pairs for 6 rods
- Overdetermined system → more robust registration

**Oblique vs Vertical Rods**:
- **Oblique rods** (40 points): Critical for determining rotation - they constrain the transformation in multiple directions
- **Vertical rods** (20 points): Primarily constrain translation along the vertical axis

**Proportional Mapping**:
- Detected rod range mapped to middle 70% of frame rod (15-85%)
- Accounts for:
  - 10% trimming applied during tracking
  - Tracking not required reaching true physical endpoints due to tracking bias

#### Correspondence Matching

The algorithm automatically determines which detected rod corresponds to which frame fiducial:

1. **Side Determination**: Left vs right based on anatomical axes
2. **Position Sorting**: Within each side, sort by anterior-posterior position
3. **Orientation Analysis**: Identify vertical vs oblique rods based on direction vector
4. **Assignment**: Map to known frame configuration

**Validation**: If correspondence quality is poor (high RMSE), the algorithm tries alternative anterior-posterior assignments and selects the best result.

### Step 7: Quality Assessment

The registration quality is assessed using:

#### Overall Registration RMSE
- Root mean square error between transformed detected points and frame points
- **Target**: < 0.5 mm (excellent), < 1.0 mm (acceptable)
- Computed using all point pairs (180-200 points)

#### Individual Rod Errors
- RMSE for each of the 6 rod correspondences
- Identifies problematic rods that may need re-detection

#### Determinant Check
- Verify det(R) = ±1 (rigid transformation with possible reflection)
- Reflections are allowed to handle anatomical flips in imaging orientation

### Step 8: Output Generation

After successful registration, the user can export results by clicking the "Save" button. The toolbox exports results in JSON format:

```json
{
  "transformation_matrix": [[...], [...], [...], [...]],
  "rmse": 1.23,
  "success": true,
  "fiducial_rods": [
    {
      "click_point": [x, y, z],
      "bottom_point": [x, y, z],
      "top_point": [x, y, z],
      "length_mm": 115.4,
      "rmse_mm": 0.08,
      "center_points": [[...], ...],
      ...
    },
    ...
  ]
}
```

## Coordinate Systems

### NIfTI World Coordinates (Input)
- Units: millimeters (mm)
- Origin: Defined by the NIfTI affine matrix
- Orientation: Determined from affine matrix (e.g., RAS, LPS, etc.)

### Leksell Frame Coordinates (Output)
- Units: millimeters (mm)
- Origin: Superior, posterior, right corner of frame
- X-axis: Right → Left (0 → 200 mm)
- Y-axis: Posterior → Anterior (0 → 200 mm)
- Z-axis: Superior → Inferior (0 → 200 mm)

### Transformation Matrix
The 4×4 transformation matrix T transforms points from NIfTI world space to frame space:

```
P_frame = T × P_nifti

where:
  P_frame = [x_frame, y_frame, z_frame, 1]ᵀ
  P_nifti = [x_nifti, y_nifti, z_nifti, 1]ᵀ
  T = 4×4 homogeneous transformation matrix
```

## Configuration Parameters

### Detection Parameters

| Parameter | Default | Description | Typical Range |
|-----------|---------|-------------|---------------|
| `intensity_threshold` | 500 HU | Minimum intensity for fiducial voxels | 400-700 HU |
| `region_size_mm` | 8.0 mm | Initial search radius | 5-10 mm |

### Tracking Parameters (Internal)

| Parameter | Value | Description |
|-----------|-------|-------------|
| Initial search radius | 5.0 mm | Used for first 10 slices (orientation detection) |
| Vertical rod radius | 3.0 mm | Search radius for vertical rods |
| Oblique rod radius | 8.0 mm | Search radius for oblique rods |
| Endpoint trimming | 10% | Percentage trimmed from each end |
| Relaxed threshold | 50% | Threshold multiplier at endpoints |
| Min consecutive failures | 3 | Stop after this many failed slices |
| Intensity drop threshold | 30% | Stop if intensity < 30% of baseline |

### Registration Parameters (Internal)

| Parameter | Value | Description |
|-----------|-------|-------------|
| Oblique rod points | 40 | Number of points sampled per oblique rod |
| Vertical rod points | 20 | Number of points sampled per vertical rod |
| Frame rod range | 15-85% | Portion of frame rod used for mapping |
| Min correspondences | 3 | Minimum rod pairs needed for registration |

## Algorithm Performance

### Accuracy
- **Tracking RMSE**: Typically 0.05-0.15 mm per rod
- **Registration RMSE**: Typically 0.5-1.0 mm overall
- **Sub-voxel precision**: Yes (uses fractional coordinates and intensity weighting)

### Speed
- **Single rod tracking**: 1-3 seconds
- **Full registration (6 rods)**: 10-20 seconds total
- **Platform**: CPU-only (NumPy/SciPy)

### Robustness
- **Deterministic**: SVD-based registration gives identical results on repeated runs
- **No outliers**: Tracking is highly accurate, no need for outlier rejection
- **Adaptive**: Search radius adapts to rod orientation
- **Endpoint handling**: Relaxed thresholds capture low-intensity rod tips

## Troubleshooting

### Poor Tracking Quality (High RMSE)

**Symptoms**: Individual rod RMSE > 0.3 mm

**Causes**:
- Poor seed point placement (e.g., clicked on artifact or edge)
- Low CT quality or artifacts
- Incorrect intensity threshold

**Solutions**:
- Delete the rod and re-click closer to rod center
- Adjust `intensity_threshold` based on scan quality
- Check CT slice thickness (should be ≤ 1mm)

### Poor Registration Quality (High Overall RMSE)

**Symptoms**: Overall registration RMSE > 3.0 mm

**Causes**:
- Incorrect correspondences (rod matching error)
- One or more rods poorly tracked
- Frame geometry mismatch

**Solutions**:
- Review individual rod RMSEs - identify and re-detect problematic rods
- Verify all 6 rods were detected correctly
- Check that scan includes complete frame (all rods visible)

### Rod Tracking Stops Too Early

**Symptoms**: Rod length much shorter than expected (~120mm)

**Causes**:
- Intensity threshold too high
- Poor image quality in certain regions
- Artifacts blocking rod

**Solutions**:
- Lower `intensity_threshold` (try 400 HU)
- Increase `region_size_mm` to 10mm
- Re-click seed point in better-quality region

## Technical References

### Algorithms
- **SVD-based rigid registration**
- **Center of mass tracking**: Implemented using `scipy.ndimage.center_of_mass` for sub-voxel precision

### Dependencies
- **NumPy**: Linear algebra and array operations
- **SciPy**: ndimage for center of mass, SVD for registration
- **NiBabel**: NIfTI file reading and affine matrix handling
- **Matplotlib**: Interactive GUI visualization

## File Outputs

### JSON Output File

```
{
  "nifti_file": "/path/to/scan.nii.gz",
  "timestamp": "2025-01-04T10:30:45",
  "config": {
    "intensity_threshold": 500,
    "region_size_mm": 8.0
  },
  "registration_result": {
    "transformation_matrix": [...],
    "rmse": 1.23,
    "success": true,
    "message": "Registration successful"
  },
  "fiducial_rods": [...],
  "individual_errors": [0.85, 1.05, 0.92, 1.15, 0.78, 1.34]
}
```

## Summary

The Leksell Frame Registration toolbox provides a reliable, semi-automated workflow for computing the transformation between CT imaging space and stereotactic frame space. Key advantages include:

- **Sub-voxel tracking accuracy** through intensity-weighted center of mass
- **Adaptive search** for both vertical and oblique rods
- **Deterministic registration** using SVD
- **Robust endpoint detection** with relaxed thresholds
- **Quality metrics** for validation and troubleshooting

The typical workflow takes 1-2 minutes per scan (including manual seed point placement) and achieves registration accuracy better than 1mm RMSE for high-quality CT scans.
