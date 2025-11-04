"""Main fiducial detector class with clean separation of concerns."""

import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Optional, Union

import nibabel as nib
import numpy as np

from ..algorithms.tracking import RodTracking
from ..registration.frame_registration import FrameRegistration
from ..utils.coordinates import voxel_to_world, world_to_voxel
from ..utils.geometry import calculate_line_deviation_stats
from ..utils.logging import log
from .exceptions import NoFiducialsFoundError
from .models import DetectorConfig, FiducialRod, FrameRegistrationResult


class FiducialDetector:
    """Core fiducial detection logic without UI dependencies."""

    def __init__(
        self, nifti_path: Union[str, Path], config: Optional[DetectorConfig] = None
    ):
        """
        Initialize detector.

        Args:
            nifti_path: Path to NIFTI file
            config: Detector configuration (uses defaults if None)
        """

        self.nifti_path = Path(nifti_path)
        self.config = config or DetectorConfig()

        # Load NIFTI data
        self.nii = nib.load(str(self.nifti_path))
        self.data = self.nii.get_fdata()
        self.affine = self.nii.affine
        self.header = self.nii.header

        # Get voxel size
        self.voxel_size = np.abs(np.diag(self.affine)[:3])
        self.region_size_voxels = int(
            self.config.region_size_mm / np.min(self.voxel_size)
        )

        # Results
        self.fiducial_rods: list[FiducialRod] = []
        self.registration_result: Optional[FrameRegistrationResult] = None

    def _find_best_seed_in_region(
        self, click_voxel: tuple[int, int, int], search_radius: int
    ) -> tuple[int, int, int]:
        """
        Find the highest intensity voxel near the clicked location.

        Args:
            click_voxel: Initial click coordinates
            search_radius: Search radius in voxels

        Returns:
            Best seed voxel coordinates
        """
        i, j, k = click_voxel

        # Define search region bounds
        i_min = max(0, i - search_radius)
        i_max = min(self.data.shape[0], i + search_radius + 1)
        j_min = max(0, j - search_radius)
        j_max = min(self.data.shape[1], j + search_radius + 1)
        k_min = max(0, k - search_radius)
        k_max = min(self.data.shape[2], k + search_radius + 1)

        # Extract region
        region = self.data[i_min:i_max, j_min:j_max, k_min:k_max]

        # Find maximum intensity in region
        max_val = np.max(region)
        log(
            "Detector",
            f"Click intensity: {self.data[click_voxel]:.0f}, Max in region: {max_val:.0f}",
        )

        # If max is below threshold, use adaptive threshold
        if max_val < self.config.intensity_threshold:
            log(
                "Detector",
                f"Max intensity {max_val:.0f} below threshold {self.config.intensity_threshold}",
            )
            log("Detector", f"Using adaptive threshold: {max_val * 0.8:.0f}")
            # Temporarily lower threshold for this detection
            # We'll still use the original threshold for component extraction

        # Find position of maximum
        max_pos = np.unravel_index(np.argmax(region), region.shape)

        # Convert back to full volume coordinates
        best_voxel = (i_min + max_pos[0], j_min + max_pos[1], k_min + max_pos[2])

        log(
            "Detector",
            f"Using seed voxel {best_voxel} with intensity {self.data[best_voxel]:.0f}",
        )
        return best_voxel

    def detect_from_click(self, click_voxel: tuple[int, int, int]) -> FiducialRod:
        """
        Detect a single fiducial rod starting from a clicked voxel.

        Args:
            click_voxel: Starting voxel coordinates

        Returns:
            Detected fiducial rod
        """
        # Simply call the single rod detection method
        return self.detect_single_rod(click_voxel)

    def detect_from_world_coord(
        self, world_coord: tuple[float, float, float]
    ) -> FiducialRod:
        """
        Detect a single fiducial rod starting from a world coordinate.

        Args:
            world_coord: Starting position in world coordinates (x, y, z) in mm

        Returns:
            Detected fiducial rod
        """
        # Convert world to voxel coordinates
        voxel_coord = world_to_voxel(self.affine, *world_coord)
        voxel_coord = tuple(int(round(v)) for v in voxel_coord)

        log("Detector", f"World coord {world_coord} -> Voxel coord {voxel_coord}")

        # Validate coordinates
        if not all(0 <= v < s for v, s in zip(voxel_coord, self.data.shape)):
            raise ValueError(f"World coordinate {world_coord} is outside volume bounds")

        # Run detection
        return self.detect_from_click(voxel_coord)

    def detect_single_rod(self, click_voxel: tuple[int, int, int]) -> FiducialRod:
        """
        Detect a single rod by tracking through slices.

        Args:
            click_voxel: Starting voxel coordinates

        Returns:
            Detected fiducial rod
        """
        import time

        start_time = time.time()

        log("Detector.single", f"Starting single rod detection from {click_voxel}")
        log(
            "Detector.single",
            f"Click intensity: {self.data[click_voxel]:.0f}, threshold: {self.config.intensity_threshold}",
        )

        # Find best seed in region (same as multi-rod detection)
        search_radius = self.region_size_voxels // 2
        click_voxel = self._find_best_seed_in_region(click_voxel, search_radius)

        # Check if the best seed has sufficient intensity
        if self.data[click_voxel] < self.config.intensity_threshold * 0.5:
            raise NoFiducialsFoundError(
                f"No valid fiducial found near click (max intensity: {self.data[click_voxel]:.0f})"
            )

        log("Detector.single", "Creating tracker")
        tracker = RodTracking(
            self.data,
            self.affine,
            self.config.intensity_threshold,
            self.region_size_voxels,
        )

        # Track through slices using adaptive algorithm
        log("Detector.single", "Starting adaptive tracking...")
        track_start = time.time()
        center_voxels, center_points, intensities = tracker.track_adaptive(click_voxel)

        log(
            "Detector.single",
            f"Tracked {len(center_points)} points in {time.time()-track_start:.2f}s",
        )

        if len(center_points) < 5:
            raise NoFiducialsFoundError(
                f"Insufficient points tracked ({len(center_points)} < 5)"
            )

        # Create rod from tracked points
        log("Detector.single", "Fitting rod to tracked points...")
        rod = self._create_rod_from_points(
            click_voxel, center_voxels, center_points, intensities
        )

        if rod is None:
            raise NoFiducialsFoundError("Failed to fit rod to tracked points")

        log(
            "Detector.single",
            f"Rod detected: length={rod.length_mm:.1f}mm, RMSE={rod.rmse_mm:.2f}mm",
        )
        log("Detector.single", f"Total time: {time.time()-start_time:.2f}s")

        self.fiducial_rods.append(rod)
        return rod

    def register_to_frame(self, frame_type: str = "leksell") -> FrameRegistrationResult:
        """
        Register detected rods to a stereotactic frame.

        Args:
            frame_type: Type of stereotactic frame

        Returns:
            Registration result
        """
        if not self.fiducial_rods:
            raise ValueError("No fiducial rods detected")

        registration = FrameRegistration(frame_type, nifti_affine=self.affine)
        # Use SVD-based registration (deterministic and accurate)
        self.registration_result = registration.register(self.fiducial_rods)

        return self.registration_result

    def _create_rod_from_points(
        self,
        click_voxel: tuple[int, int, int],
        center_voxels: np.ndarray,
        center_points: np.ndarray,
        intensities: np.ndarray,
    ) -> Optional[FiducialRod]:
        """Create a FiducialRod from tracked points."""
        if len(center_points) < 5:
            return None

        # Use all tracked points directly for registration (no refinement needed)
        # Testing showed that using all points improves accuracy, especially for oblique rods.

        # Store the true detected endpoints before trimming (for visualization)
        true_endpoint1 = center_points[0].copy()
        true_endpoint2 = center_points[-1].copy()

        # Trim 10% of points from each end to avoid tracking artifacts and
        # contamination from adjacent rods (e.g., vertical rod biased by oblique rod at ends)
        n_points = len(center_points)
        start_idx = max(0, int(n_points * 0.10))
        end_idx = max(start_idx + 1, int(n_points * 0.90))

        # Slice arrays to keep only middle 80% of tracked points
        center_points = center_points[start_idx:end_idx]
        center_voxels = center_voxels[start_idx:end_idx]
        intensities = intensities[start_idx:end_idx]

        log(
            "Detector.single",
            f"Trimmed to {len(center_points)} points (removed {n_points - len(center_points)} from ends)",
        )

        if len(center_points) < 5:
            return None

        # Fit 3D line to tracked points using PCA (principal component analysis)
        # Find the line that minimizes perpendicular distances to all points
        centroid = np.mean(center_points, axis=0)

        # Center the points
        centered_points = center_points - centroid

        # Compute covariance matrix
        cov_matrix = np.cov(centered_points.T)

        # Find principal direction (eigenvector with largest eigenvalue)
        eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
        # Largest eigenvalue is last (eigh returns in ascending order)
        direction = eigenvectors[:, -1]

        # Ensure direction points from first to last point (for consistency)
        vec_to_last = center_points[-1] - center_points[0]
        if np.dot(direction, vec_to_last) < 0:
            direction = -direction

        direction = direction / np.linalg.norm(direction)

        # Endpoints are now simply the first and last trimmed points
        endpoint1 = center_points[0]
        endpoint2 = center_points[-1]

        # Determine which endpoint is superior using anatomical orientation from NIfTI
        # For Leksell frame: bottom_point should be superior, top_point should be inferior
        labels = nib.orientations.aff2axcodes(self.affine)

        # Find superior-inferior axis
        si_axis = None
        increases_to_superior = False
        for i, label in enumerate(labels):
            if label in ("S", "I"):
                si_axis = i
                increases_to_superior = label == "S"
                break

        if si_axis is not None:
            # Compare endpoints along S-I axis
            if increases_to_superior:
                # Axis increases toward superior, so higher value = more superior
                if endpoint1[si_axis] > endpoint2[si_axis]:
                    bottom_point = endpoint1  # Superior (start)
                    top_point = endpoint2  # Inferior (end)
                else:
                    bottom_point = endpoint2  # Superior (start)
                    top_point = endpoint1  # Inferior (end)
            else:
                # Axis increases toward inferior, so lower value = more superior
                if endpoint1[si_axis] < endpoint2[si_axis]:
                    bottom_point = endpoint1  # Superior (start)
                    top_point = endpoint2  # Inferior (end)
                else:
                    bottom_point = endpoint2  # Superior (start)
                    top_point = endpoint1  # Inferior (end)
        else:
            # Fallback: use arbitrary order if S-I axis not found
            bottom_point = endpoint1
            top_point = endpoint2

        # Apply same anatomical ordering to true detected endpoints
        if si_axis is not None:
            if increases_to_superior:
                if true_endpoint1[si_axis] > true_endpoint2[si_axis]:
                    true_bottom_point = true_endpoint1  # Superior
                    true_top_point = true_endpoint2  # Inferior
                else:
                    true_bottom_point = true_endpoint2  # Superior
                    true_top_point = true_endpoint1  # Inferior
            else:
                if true_endpoint1[si_axis] < true_endpoint2[si_axis]:
                    true_bottom_point = true_endpoint1  # Superior
                    true_top_point = true_endpoint2  # Inferior
                else:
                    true_bottom_point = true_endpoint2  # Superior
                    true_top_point = true_endpoint1  # Inferior
        else:
            true_bottom_point = true_endpoint1
            true_top_point = true_endpoint2

        # Calculate length and detailed deviation statistics
        length_mm = np.linalg.norm(top_point - bottom_point)

        # Calculate detailed statistics about deviation from fitted line
        deviation_stats = calculate_line_deviation_stats(
            center_points, centroid, direction
        )
        rmse_mm = deviation_stats["rmse"]

        # Log detailed statistics
        log("Detector.single", "Deviation from fitted line:")
        log("Detector.single", f"  RMSE: {deviation_stats['rmse']:.3f}mm")
        log("Detector.single", f"  Mean: {deviation_stats['mean']:.3f}mm")
        log("Detector.single", f"  Std:  {deviation_stats['std']:.3f}mm")
        log("Detector.single", f"  Min:  {deviation_stats['min']:.3f}mm")
        log("Detector.single", f"  Max:  {deviation_stats['max']:.3f}mm")
        log("Detector.single", f"  Median: {deviation_stats['median']:.3f}mm")
        log(
            "Detector.single",
            f"  P25-P75: {deviation_stats['p25']:.3f} - {deviation_stats['p75']:.3f}mm",
        )
        log("Detector.single", f"  P95: {deviation_stats['p95']:.3f}mm")

        # Convert click voxel to world coordinates
        click_world = voxel_to_world(self.affine, *click_voxel)

        # Calculate t-values for line parameters (used for interpolation in some tools)
        t_start = np.dot(bottom_point - centroid, direction)
        t_end = np.dot(top_point - centroid, direction)

        return FiducialRod(
            click_point=click_world,
            click_voxel=click_voxel,
            center_points=center_points,
            center_voxels=center_voxels,
            intensities=intensities,
            line_params={
                "center": centroid.tolist(),
                "direction": direction.tolist(),
                "min_t": float(min(t_start, t_end)),
                "max_t": float(max(t_start, t_end)),
            },
            bottom_point=tuple(bottom_point),
            top_point=tuple(top_point),
            true_bottom_point=tuple(true_bottom_point),
            true_top_point=tuple(true_top_point),
            length_mm=float(length_mm),
            rmse_mm=float(rmse_mm),
        )

    def clear_detections(self) -> None:
        """Clear all detected rods."""
        self.fiducial_rods.clear()
        self.registration_result = None

    def save_results(self, output_path: Union[str, Path]) -> None:
        """
        Save detection results to file.

        Args:
            output_path: Path to save results (supports .json and .csv)
        """
        output_path = Path(output_path)

        if output_path.suffix.lower() == ".json":
            self._save_json(output_path)
        elif output_path.suffix.lower() == ".csv":
            self._save_csv(output_path)
        else:
            raise ValueError(f"Unsupported file format: {output_path.suffix}")

    def _save_json(self, filepath: Path) -> None:
        """Save results as JSON."""
        data = {
            "nifti_file": str(self.nifti_path),
            "detection_time": datetime.now().isoformat(),
            "config": {
                "region_size_mm": self.config.region_size_mm,
                "intensity_threshold": self.config.intensity_threshold,
            },
            "fiducial_rods": [rod.to_dict() for rod in self.fiducial_rods],
        }

        if self.registration_result:
            data["registration"] = self.registration_result.to_dict()

        with open(filepath, "w") as f:
            json.dump(data, f, indent=2)

    def _save_csv(self, filepath: Path) -> None:
        """Save results as CSV."""
        rows = []

        for i, rod in enumerate(self.fiducial_rods):
            row = {
                "rod_index": i,
                "bottom_x": rod.bottom_point[0],
                "bottom_y": rod.bottom_point[1],
                "bottom_z": rod.bottom_point[2],
                "top_x": rod.top_point[0],
                "top_y": rod.top_point[1],
                "top_z": rod.top_point[2],
                "length_mm": rod.length_mm,
                "rmse_mm": rod.rmse_mm,
                "n_points": len(rod.center_points),
            }
            rows.append(row)

        if rows:
            with open(filepath, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
