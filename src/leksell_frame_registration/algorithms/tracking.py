"""Rod tracking algorithms for following fiducials through slices."""

from typing import Optional

import numpy as np
from scipy import ndimage

from ..utils.coordinates import voxel_to_world
from ..utils.logging import log


class RodTracking:
    """Algorithms for tracking rods through slices."""

    def __init__(
        self,
        data: np.ndarray,
        affine: np.ndarray,
        intensity_threshold: float = 500,
        region_size_voxels: int = 10,
    ):
        """
        Initialize rod tracking.

        Args:
            data: 3D volume data
            affine: Affine transformation matrix
            intensity_threshold: Minimum intensity for rod voxels
            region_size_voxels: Size of region to extract around rod (initial value)
        """
        self.data = data
        self.affine = affine
        self.intensity_threshold = intensity_threshold
        self.region_size_voxels = region_size_voxels

        # Extract voxel size from affine for dynamic radius calculation
        self.voxel_size = np.abs(np.diag(affine)[:3])
        self.min_voxel_size = np.min(self.voxel_size)

    def track_adaptive(
        self, start_voxel: tuple[int, int, int], slice_axis: int = 2
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Track rod through slices using PROPER 2D slice-by-slice tracking.

        For each slice, we:
        1. Extract the 2D slice plane
        2. Search a 2D region in that plane around the previous position
        3. Find 2D center of mass in that plane only
        4. Convert back to 3D coordinates (Z is always at the slice)

        Uses dynamic search radius based on detected rod orientation:
        - Vertical rods: 3mm radius
        - Oblique rods: 8mm radius

        Args:
            start_voxel: Starting voxel coordinates (i, j, k)
            slice_axis: Axis along which to track (0=sagittal, 1=coronal, 2=axial)

        Returns:
            center_voxels: Nx3 array of center voxels (fractional for sub-voxel precision)
            center_points: Nx3 array of center points in world coords
            intensities: N array of mean intensities
        """
        log("Tracking.adaptive", f"Starting from {start_voxel}, axis={slice_axis}")
        log("Tracking.adaptive", f"Start intensity: {self.data[start_voxel]:.0f}")

        center_voxels = []
        center_points = []
        intensities = []

        # Start with initial search radius (5mm) for orientation detection
        initial_search_radius_mm = 5.0

        # Current slice
        current_slice = start_voxel[slice_axis]
        data_shape = self.data.shape

        # Find initial 2D center in seed slice
        initial_center_2d = self._find_center_in_slice(
            start_voxel, current_slice, slice_axis, initial_search_radius_mm
        )
        if initial_center_2d is None:
            log("Tracking.adaptive", "Failed to find rod in seed slice")
            return np.empty((0, 3)), np.empty((0, 3)), np.empty(0)

        # Track in both directions
        orientation_determined = False
        search_radius_mm = initial_search_radius_mm

        for direction in [1, -1]:
            direction_name = "forward" if direction == 1 else "backward"
            log(
                "Tracking.adaptive",
                f"Tracking {direction_name} from slice {current_slice}",
            )

            slice_idx = current_slice + direction
            prev_center_2d = initial_center_2d.copy()  # 2D position in the plane
            slices_tracked = 0
            direction_centers = []

            # Track intensity and region sizes for detecting rod endpoint
            recent_intensities = []
            recent_region_sizes = []
            baseline_intensity = self.data[tuple(start_voxel)]
            consecutive_failures = 0
            max_consecutive_failures = 3  # Allow a few failed slices before stopping

            while 0 <= slice_idx < data_shape[slice_axis]:
                relaxed = consecutive_failures > 0
                # Check if we should determine orientation
                if not orientation_determined and len(direction_centers) >= 10:
                    # Calculate trajectory direction from world coordinates
                    trajectory_world = np.array(
                        [voxel_to_world(self.affine, *v) for v in direction_centers]
                    )
                    direction_vec = trajectory_world[-1] - trajectory_world[0]
                    direction_vec = direction_vec / np.linalg.norm(direction_vec)

                    # Check Z-component
                    z_component = abs(direction_vec[2])

                    if z_component > 0.9:
                        search_radius_mm = 3.0
                        log(
                            "Tracking.adaptive",
                            f"Detected VERTICAL rod (z={z_component:.3f}), using 3mm radius",
                        )
                    else:
                        search_radius_mm = 8.0
                        log(
                            "Tracking.adaptive",
                            f"Detected OBLIQUE rod (z={z_component:.3f}), using 8mm radius",
                        )

                    orientation_determined = True

                # Create seed point for this slice (use previous 2D position + current slice)
                seed_voxel_3d = prev_center_2d.copy()
                seed_voxel_3d[slice_axis] = slice_idx

                # Find center in this slice (2D search only!)
                # Use relaxed threshold at endpoints to continue tracking through lower intensity regions
                center_2d = self._find_center_in_slice(
                    seed_voxel_3d,
                    slice_idx,
                    slice_axis,
                    search_radius_mm,
                    relaxed=relaxed,
                )

                if center_2d is None:
                    consecutive_failures += 1
                    if consecutive_failures >= max_consecutive_failures:
                        log(
                            "Tracking.adaptive",
                            f"Failed to find rod in {consecutive_failures} consecutive slices at {slice_idx}, stopping {direction_name} tracking",
                        )
                        break
                    # Skip this slice but continue tracking
                    slice_idx += direction
                    continue

                # Reset failure counter on success
                consecutive_failures = 0

                # Convert to world coordinates
                center_world = voxel_to_world(self.affine, *center_2d)

                # Calculate mean intensity in region before storing
                slice_2d = self._extract_2d_slice(slice_idx, slice_axis)
                region_2d, region_offset = self._extract_2d_region(
                    slice_2d, center_2d, slice_axis, search_radius_mm
                )

                mean_intensity = 0.0
                if region_2d is not None:
                    mask = (
                        region_2d > (self.intensity_threshold * 0.5)
                        if relaxed
                        else region_2d > self.intensity_threshold
                    )
                    if np.any(mask):
                        mean_intensity = float(np.mean(region_2d[mask]))

                # Track recent intensities and region sizes for endpoint detection
                recent_intensities.append(mean_intensity)
                if len(recent_intensities) > 10:
                    recent_intensities.pop(0)  # Keep only last 10
                recent_region_sizes.append(np.sum(mask))

                if len(recent_region_sizes) > 10:
                    recent_region_sizes.pop(0)  # Keep only last 10

                # Check for significant intensity drop-off (indicating rod endpoint)
                if len(recent_intensities) >= 5:
                    avg_recent = np.mean(recent_intensities[-5:])
                    avg_recent_size = np.mean(recent_region_sizes[-5:])
                    # Stop if intensity drops below 30% of baseline
                    if avg_recent < baseline_intensity * 0.3:
                        log(
                            "Tracking.adaptive",
                            f"Intensity drop-off detected at slice {slice_idx} ({avg_recent:.0f} < {baseline_intensity*0.3:.0f}), stopping {direction_name} tracking",
                        )
                        break
                    # Check for significant jumps in intensity, indicating that
                    # the tracking has spread outside of the rod
                    if mean_intensity > avg_recent * 1.5:
                        log(
                            "Tracking.adaptive",
                            f"Intensity jump detected at slice {slice_idx} ({mean_intensity:.0f} > {avg_recent*1.5:.0f}), stopping {direction_name} tracking",
                        )
                        break

                    # Check for significant jumps in region size, indicating
                    # that the tracking has spread outside of the rod
                    if np.sum(mask) > avg_recent_size * 1.5:
                        log(
                            "Tracking.adaptive",
                            f"Vooxel count jump detected at slice {slice_idx} ({np.sum(mask):.0f} > {avg_recent_size*1.5:.0f}), stopping {direction_name} tracking",
                        )
                        break

                # Store results
                center_voxels.append(center_2d)
                center_points.append(center_world)
                intensities.append(mean_intensity)

                # Track for orientation detection
                direction_centers.append(center_2d.copy())

                # Update for next iteration (use 2D position only)
                prev_center_2d = center_2d
                slice_idx += direction
                slices_tracked += 1

            log(
                "Tracking.adaptive", f"Tracked {slices_tracked} slices {direction_name}"
            )

        # Combine results
        if center_voxels:
            center_voxels = np.array(center_voxels)
            center_points = np.array(center_points)
            intensities = np.array(intensities)

            # Sort by slice index
            sort_idx = np.argsort(center_voxels[:, slice_axis])
            center_voxels = center_voxels[sort_idx]
            center_points = center_points[sort_idx]
            intensities = intensities[sort_idx]
        else:
            center_voxels = np.empty((0, 3))
            center_points = np.empty((0, 3))
            intensities = np.empty(0)

        log("Tracking.adaptive", f"Total points tracked: {len(center_voxels)}")
        if len(intensities) > 0:
            log(
                "Tracking.adaptive",
                f"Intensity range: {np.min(intensities):.0f} - {np.max(intensities):.0f}",
            )

        return center_voxels, center_points, intensities

    def _extract_2d_slice(self, slice_idx: int, slice_axis: int) -> np.ndarray:
        """
        Extract a 2D slice from the volume.

        Args:
            slice_idx: Index of the slice
            slice_axis: Axis along which we're slicing (0=sagittal, 1=coronal, 2=axial)

        Returns:
            2D array representing the slice
        """
        if slice_axis == 0:  # Sagittal
            return self.data[slice_idx, :, :]
        elif slice_axis == 1:  # Coronal
            return self.data[:, slice_idx, :]
        else:  # Axial (2)
            return self.data[:, :, slice_idx]

    def _extract_2d_region(
        self,
        slice_2d: np.ndarray,
        center_voxel: np.ndarray,
        slice_axis: int,
        radius_mm: float,
    ) -> tuple[Optional[np.ndarray], Optional[tuple[int, int]]]:
        """
        Extract a 2D region from a slice around a center point.

        Args:
            slice_2d: The 2D slice array
            center_voxel: 3D voxel coordinates (even though we're in 2D, we need to know which axes)
            slice_axis: Which axis is the slice plane (0, 1, or 2)
            radius_mm: Radius in mm

        Returns:
            2D region array, and offset (min corner in 2D slice coordinates)
        """
        # Determine which 2D coordinates we're using
        if slice_axis == 0:  # Sagittal - YZ plane
            coord1, coord2 = center_voxel[1], center_voxel[2]
            voxel_size1, voxel_size2 = self.voxel_size[1], self.voxel_size[2]
        elif slice_axis == 1:  # Coronal - XZ plane
            coord1, coord2 = center_voxel[0], center_voxel[2]
            voxel_size1, voxel_size2 = self.voxel_size[0], self.voxel_size[2]
        else:  # Axial (2) - XY plane
            coord1, coord2 = center_voxel[0], center_voxel[1]
            voxel_size1, voxel_size2 = self.voxel_size[0], self.voxel_size[1]

        # Convert mm radius to voxels (accounting for anisotropic voxels)
        radius_voxels1 = int(radius_mm / voxel_size1)
        radius_voxels2 = int(radius_mm / voxel_size2)

        # Calculate bounds in 2D slice coordinates
        min1 = max(0, int(coord1 - radius_voxels1))
        max1 = min(slice_2d.shape[0], int(coord1 + radius_voxels1 + 1))
        min2 = max(0, int(coord2 - radius_voxels2))
        max2 = min(slice_2d.shape[1], int(coord2 + radius_voxels2 + 1))

        # Check if region is valid
        if max1 <= min1 or max2 <= min2:
            return None, None

        # Extract 2D region
        region_2d = slice_2d[min1:max1, min2:max2]

        return region_2d, (min1, min2)

    def _find_center_in_slice(
        self,
        seed_voxel: np.ndarray,
        slice_idx: int,
        slice_axis: int,
        search_radius_mm: float,
        relaxed: bool = False,
    ) -> Optional[np.ndarray]:
        """
        Find 2D center of mass in a single slice.

        This is the KEY method: we ONLY search in the 2D plane of the slice.

        Args:
            seed_voxel: 3D voxel coordinates to start search (only 2D position used)
            slice_idx: Which slice to search in
            slice_axis: Which axis is the slice (0, 1, or 2)
            search_radius_mm: Search radius in mm
            relaxed: If True, use relaxed thresholds for detecting endpoints (50% threshold, min 3 voxels)

        Returns:
            3D voxel coordinates with sub-voxel precision (fractional), or None if not found
            Note: The slice_axis coordinate will always be exactly slice_idx
        """
        # Extract the 2D slice
        slice_2d = self._extract_2d_slice(slice_idx, slice_axis)

        # Extract 2D region around seed point
        region_2d, region_offset = self._extract_2d_region(
            slice_2d, seed_voxel, slice_axis, search_radius_mm
        )

        if region_2d is None or region_2d.size == 0:
            return None

        # Use relaxed threshold at endpoints to capture lower-intensity rod tips
        threshold = (
            self.intensity_threshold * 0.5 if relaxed else self.intensity_threshold
        )
        min_voxels = 3 if relaxed else 5

        # Create binary mask of high-intensity voxels
        mask = region_2d > threshold

        if not np.any(mask):
            return None

        # Check minimum number of voxels
        if np.sum(mask) < min_voxels:
            return None

        # Create intensity-weighted image (zero out below-threshold voxels)
        weights = region_2d * mask

        # Use scipy's center_of_mass for 2D - this returns (row, col) in region coordinates
        center_2d_local = ndimage.center_of_mass(weights)

        # Convert from region coordinates to full slice coordinates
        center_2d_slice = np.array(
            [
                center_2d_local[0] + region_offset[0],
                center_2d_local[1] + region_offset[1],
            ]
        )

        # Convert back to 3D voxel coordinates
        # The slice_axis coordinate is always exactly at slice_idx
        center_3d = np.zeros(3)

        if slice_axis == 0:  # Sagittal - YZ plane
            center_3d[0] = slice_idx
            center_3d[1] = center_2d_slice[0]
            center_3d[2] = center_2d_slice[1]
        elif slice_axis == 1:  # Coronal - XZ plane
            center_3d[0] = center_2d_slice[0]
            center_3d[1] = slice_idx
            center_3d[2] = center_2d_slice[1]
        else:  # Axial (2) - XY plane
            center_3d[0] = center_2d_slice[0]
            center_3d[1] = center_2d_slice[1]
            center_3d[2] = slice_idx

        return center_3d

    def _is_valid_region(self, region: np.ndarray) -> bool:
        """Check if a region contains valid rod data."""
        if region.size == 0:
            return False

        # Check if enough high-intensity voxels
        high_intensity_mask = region > self.intensity_threshold
        return np.sum(high_intensity_mask) >= 5
