"""Frame registration algorithms for fiducial detection."""

from dataclasses import dataclass
from typing import Optional

import nibabel as nib
import numpy as np
from scipy.spatial.transform import Rotation

from ..core.models import FiducialRod, FrameRegistrationResult


@dataclass
class FrameFiducial:
    """Reference frame fiducial marker."""

    name: str
    start_point: np.ndarray
    end_point: np.ndarray
    direction: np.ndarray

    @property
    def midpoint(self) -> np.ndarray:
        """Get midpoint of fiducial."""
        return (self.start_point + self.end_point) / 2


class FrameRegistration:
    """Handle stereotactic frame registration."""

    # Standard frame fiducial positions - Leksell stereotactic frame
    # Coordinate system: Origin at superior, posterior, right corner
    # X increases right→left (0→200), Y increases posterior→anterior (0→200), Z increases superior→inferior (0→200)
    FRAME_CONFIGS = {
        "leksell": {
            "fiducials": [
                # Left side (X=195)
                {
                    "name": "left_posterior",
                    "start": [195.0, 40.0, 40.0],
                    "end": [195.0, 40.0, 160.0],
                },  # Vertical (superior to inferior)
                {
                    "name": "left_oblique",
                    "start": [195.0, 40.0, 40.0],
                    "end": [195.0, 160.0, 160.0],
                },  # Diagonal (posterior-superior to anterior-inferior)
                {
                    "name": "left_anterior",
                    "start": [195.0, 160.0, 40.0],
                    "end": [195.0, 160.0, 160.0],
                },  # Vertical (superior to inferior)
                # Right side (X=5)
                {
                    "name": "right_posterior",
                    "start": [5.0, 40.0, 40.0],
                    "end": [5.0, 40.0, 160.0],
                },  # Vertical (superior to inferior)
                {
                    "name": "right_oblique",
                    "start": [5.0, 40.0, 40.0],
                    "end": [5.0, 160.0, 160.0],
                },  # Diagonal (posterior-superior to anterior-inferior)
                {
                    "name": "right_anterior",
                    "start": [5.0, 160.0, 40.0],
                    "end": [5.0, 160.0, 160.0],
                },  # Vertical (superior to inferior)
            ]
        }
    }

    def __init__(
        self, frame_type: str = "leksell", nifti_affine: Optional[np.ndarray] = None
    ):
        """
        Initialize frame registration.

        Args:
            frame_type: Type of stereotactic frame
            nifti_affine: 4x4 affine matrix from NIfTI file (for determining anatomical orientations)
        """
        self.frame_type = frame_type
        self.detected_rods: Optional[list[FiducialRod]] = None
        self.correspondences: Optional[dict[int, int]] = None
        self.transformation_matrix: Optional[np.ndarray] = None
        self.registration_error: Optional[dict] = None
        self.nifti_affine = nifti_affine

        # Determine anatomical axes first if affine is provided
        self.anatomical_axes = (
            self._determine_anatomical_axes() if nifti_affine is not None else None
        )

        # Now load frame fiducials (which may use anatomical_axes)
        self.frame_fiducials = self._load_frame_fiducials(frame_type)

    def _determine_anatomical_axes(self) -> dict[str, dict]:
        """
        Determine anatomical axes from NIfTI affine matrix.
        Uses nibabel to interpret the orientation codes.

        Returns:
            Dictionary with anatomical axis information
        """
        if self.nifti_affine is None:
            return None

        # Get the axis labels (e.g., 'RAS', 'LPS', etc.)
        labels = nib.orientations.aff2axcodes(self.nifti_affine)

        print(f"[Registration] NIfTI orientation codes: {labels}")

        # Determine which axis corresponds to left-right
        lr_info = {}
        ap_info = {}
        si_info = {}

        for i, label in enumerate(labels):
            if label in ("L", "R"):  # Left-Right axis
                # Check the actual direction from the affine matrix
                # The sign of the affine determines the actual direction
                direction_vector = self.nifti_affine[:3, i]
                dominant_component = np.argmax(np.abs(direction_vector))
                sign = np.sign(direction_vector[dominant_component])

                lr_info = {
                    "axis": i,
                    "label": label,
                    "direction": direction_vector,
                    "increases_to_left": label == "L",  # True if label says Left
                    "sign": sign,  # Sign of the dominant component
                }
            elif label in ("A", "P"):  # Anterior-Posterior axis
                direction_vector = self.nifti_affine[:3, i]
                dominant_component = np.argmax(np.abs(direction_vector))
                sign = np.sign(direction_vector[dominant_component])

                ap_info = {
                    "axis": i,
                    "label": label,
                    "direction": direction_vector,
                    "increases_to_anterior": label
                    == "A",  # True if label says Anterior
                    "sign": sign,
                }
            elif label in ("S", "I"):  # Superior-Inferior axis
                direction_vector = self.nifti_affine[:3, i]
                dominant_component = np.argmax(np.abs(direction_vector))
                sign = np.sign(direction_vector[dominant_component])

                si_info = {
                    "axis": i,
                    "label": label,
                    "direction": direction_vector,
                    "increases_to_superior": label
                    == "S",  # True if label says Superior
                    "sign": sign,
                }

        axes_info = {
            "left_right": lr_info,
            "anterior_posterior": ap_info,
            "superior_inferior": si_info,
            "orientation_string": "".join(labels),
        }

        print("[Registration] Anatomical axes determined:")
        print(
            f"  L-R axis: {lr_info.get('axis', 'unknown')}, increases to {'left' if lr_info.get('increases_to_left') else 'right'}"
        )
        print(
            f"  A-P axis: {ap_info.get('axis', 'unknown')}, increases to {'anterior' if ap_info.get('increases_to_anterior') else 'posterior'}"
        )
        print(
            f"  S-I axis: {si_info.get('axis', 'unknown')}, increases to {'superior' if si_info.get('increases_to_superior') else 'inferior'}"
        )

        return axes_info

    def _load_frame_fiducials(self, frame_type: str) -> list[FrameFiducial]:
        """Load reference frame fiducial positions in standard frame coordinates."""
        if frame_type not in self.FRAME_CONFIGS:
            raise ValueError(f"Unknown frame type: {frame_type}")

        fiducials = []
        for fid_config in self.FRAME_CONFIGS[frame_type]["fiducials"]:
            start = np.array(fid_config["start"])
            end = np.array(fid_config["end"])
            direction = (end - start) / np.linalg.norm(end - start)

            fiducials.append(
                FrameFiducial(
                    name=fid_config["name"],
                    start_point=start,
                    end_point=end,
                    direction=direction,
                )
            )

        return fiducials

    def _create_coordinate_system_transform(self) -> np.ndarray:
        """
        Create a transformation matrix to convert from NIfTI coordinate system to frame coordinate system.

        The frame coordinate system is:
        - X increases right→left (0→200)
        - Y increases posterior→anterior (0→200)
        - Z increases superior→inferior (0→200)

        Returns:
            4x4 transformation matrix
        """
        if not self.anatomical_axes:
            return np.eye(4)

        # Create the transformation matrix
        transform = np.eye(4)

        lr_info = self.anatomical_axes.get("left_right", {})
        ap_info = self.anatomical_axes.get("anterior_posterior", {})
        si_info = self.anatomical_axes.get("superior_inferior", {})

        # Build the rotation/flip matrix
        rotation = np.zeros((3, 3))

        # Map NIfTI axes to frame axes
        # Frame X (right-left) corresponds to NIfTI L-R axis
        if lr_info:
            nifti_lr_axis = lr_info["axis"]
            sign = lr_info.get("sign", 1)

            # Frame X increases toward left (195 is left, 5 is right)
            # NIfTI LAS with negative X means X decreases toward left (more negative = more left)
            # So we need to flip X axis
            if lr_info["increases_to_left"]:
                # NIfTI says "L" (increases to left)
                if sign < 0:
                    # Negative sign means X decreases to left, need to flip
                    rotation[0, nifti_lr_axis] = -1
                else:
                    # Positive sign, no flip
                    rotation[0, nifti_lr_axis] = 1
            else:
                # NIfTI says "R" (increases to right)
                if sign > 0:
                    # Positive sign, need to flip for frame
                    rotation[0, nifti_lr_axis] = -1
                else:
                    rotation[0, nifti_lr_axis] = 1

        # Frame Y (posterior-anterior) corresponds to NIfTI A-P axis
        if ap_info:
            nifti_ap_axis = ap_info["axis"]
            sign = ap_info.get("sign", 1)

            # Frame Y increases toward anterior
            if ap_info["increases_to_anterior"]:
                rotation[1, nifti_ap_axis] = 1 if sign > 0 else -1
            else:
                # NIfTI increases to posterior, frame increases to anterior, so flip
                rotation[1, nifti_ap_axis] = -1 if sign > 0 else 1

        # Frame Z (superior-inferior) corresponds to NIfTI S-I axis
        if si_info:
            nifti_si_axis = si_info["axis"]
            sign = si_info.get("sign", 1)

            # Frame Z increases toward inferior (40 is superior, 160 is inferior)
            # NIfTI LAS with positive Z means Z increases to superior
            # So we need to flip Z axis
            if si_info["increases_to_superior"]:
                # NIfTI says "S" (increases to superior), frame increases to inferior
                if sign > 0:
                    # Positive sign, need to flip
                    rotation[2, nifti_si_axis] = -1
                else:
                    rotation[2, nifti_si_axis] = 1
            else:
                # NIfTI says "I" (increases to inferior), same as frame
                if sign > 0:
                    rotation[2, nifti_si_axis] = 1
                else:
                    rotation[2, nifti_si_axis] = -1

        transform[:3, :3] = rotation

        print("\n[Registration] Coordinate system transformation matrix:")
        print(
            f"  From NIfTI {self.anatomical_axes['orientation_string']} to Frame coordinate system"
        )
        print(rotation)

        return transform

    def _transform_frame_to_nifti_orientation(self, point: np.ndarray) -> np.ndarray:
        """
        Transform frame reference coordinates to match NIfTI orientation.

        The Leksell frame uses a specific coordinate system:
        - X increases right→left (0→200), so X=195 is left, X=5 is right
        - Y increases posterior→anterior (0→200), so Y=40 is posterior, Y=160 is anterior
        - Z increases superior→inferior (0→200), so Z=40 is superior, Z=160 is inferior

        We need to transform these to match the NIfTI's actual orientation.
        """
        if not self.anatomical_axes:
            return point

        transformed = np.zeros(3)

        # Handle each anatomical axis
        lr_info = self.anatomical_axes.get("left_right", {})
        ap_info = self.anatomical_axes.get("anterior_posterior", {})
        si_info = self.anatomical_axes.get("superior_inferior", {})

        # Transform based on NIfTI orientation
        # The frame X-axis (right-left) maps to the NIfTI's L-R axis
        if lr_info:
            axis_idx = lr_info["axis"]
            sign = lr_info.get("sign", 1)

            # Frame X: 195=left, 5=right (X increases toward left)
            # Need to map this to the NIfTI's L-R axis
            if lr_info["increases_to_left"]:
                if sign > 0:
                    # NIfTI axis increases to left, positive sign
                    transformed[axis_idx] = point[0] - 100  # Center at 100
                else:
                    # NIfTI axis labeled as increasing to left but has negative sign
                    # This means smaller values are actually more left
                    transformed[axis_idx] = 100 - point[0]  # Flip the axis
            else:
                # NIfTI axis increases to right
                if sign > 0:
                    transformed[axis_idx] = 200 - point[0]  # Flip: 195→5, 5→195
                else:
                    transformed[axis_idx] = point[0] - 100  # Center at 100 with flip

        # Transform A-P axis
        if ap_info:
            axis_idx = ap_info["axis"]
            sign = ap_info.get("sign", 1)

            # Frame Y: 40=posterior, 160=anterior (Y increases toward anterior)
            if ap_info["increases_to_anterior"]:
                if sign > 0:
                    transformed[axis_idx] = point[1] - 100  # Center at 100
                else:
                    transformed[axis_idx] = 100 - point[1]  # Flip
            else:
                # NIfTI axis increases to posterior
                if sign > 0:
                    transformed[axis_idx] = 200 - point[1]  # Flip: 160→40, 40→160
                else:
                    transformed[axis_idx] = point[1] - 100  # Center at 100 with flip

        # Transform S-I axis
        if si_info:
            axis_idx = si_info["axis"]
            sign = si_info.get("sign", 1)

            # Frame Z: 40=superior, 160=inferior (Z increases toward inferior)
            if si_info["increases_to_superior"]:
                # NIfTI increases toward superior, frame increases toward inferior
                if sign > 0:
                    transformed[axis_idx] = 200 - point[2]  # Flip: 40→160, 160→40
                else:
                    transformed[axis_idx] = point[2] - 100  # Center at 100 with flip
            else:
                # NIfTI increases toward inferior (same as frame)
                if sign > 0:
                    transformed[axis_idx] = point[2] - 100  # Center at 100
                else:
                    transformed[axis_idx] = 100 - point[2]  # Flip

        return transformed

    def register(
        self, detected_rods: list[FiducialRod]
    ) -> FrameRegistrationResult:
        """
        Register detected rods to reference frame using SVD.

        Args:
            detected_rods: List of detected fiducial rods (in NIfTI world coordinates)

        Returns:
            Registration result with transformation from NIfTI to frame space
        """
        # Store original detected rods
        original_rods = detected_rods
        self.detected_rods = detected_rods

        # NEW APPROACH: Transform frame space to match NIfTI orientation
        # This avoids large rotations in the registration
        coord_transform = None
        transformed_frame_fiducials = None

        if self.anatomical_axes:
            # Check if we expect large rotations based on orientation
            lr_info = self.anatomical_axes.get("left_right", {})
            si_info = self.anatomical_axes.get("superior_inferior", {})

            # For LAS with negative X and S orientation, we expect ~180° rotations
            expects_large_rotations = (
                lr_info.get("label") == "L"
                and lr_info.get("sign", 1) < 0
                and si_info.get("label") == "S"
            )

            if expects_large_rotations:
                print(
                    "\n[Registration] Transforming frame space to match NIfTI orientation"
                )
                print("[Registration] This avoids large rotations during registration")

                # Create coordinate transformation that inverts X and Z axes
                # This transforms frame space to match the NIfTI orientation
                coord_transform = np.eye(4)
                coord_transform[0, 0] = -1  # Invert X axis
                coord_transform[2, 2] = -1  # Invert Z axis

                print(
                    "[Registration] Coordinate transformation (frame to NIfTI-aligned):"
                )
                print(
                    np.array2string(
                        coord_transform[:3, :3], precision=2, suppress_small=True
                    )
                )

                # Transform frame fiducials to NIfTI-aligned space
                transformed_frame_fiducials = []
                for fid in self.frame_fiducials:
                    # Transform start and end points
                    start_h = np.append(fid.start_point, 1)
                    end_h = np.append(fid.end_point, 1)

                    start_transformed = (coord_transform @ start_h)[:3]
                    end_transformed = (coord_transform @ end_h)[:3]

                    # Create transformed fiducial
                    direction = (end_transformed - start_transformed) / np.linalg.norm(
                        end_transformed - start_transformed
                    )
                    transformed_fid = FrameFiducial(
                        name=fid.name,
                        start_point=start_transformed,
                        end_point=end_transformed,
                        direction=direction,
                    )
                    transformed_frame_fiducials.append(transformed_fid)

                # Temporarily replace frame fiducials for registration
                self.original_frame_fiducials = self.frame_fiducials
                self.frame_fiducials = transformed_frame_fiducials

                # IMPORTANT: Keep the original anatomical axes!
                # The detected rods are still in the original NIfTI space,
                # so we need to use the original anatomical orientation to determine left/right.
                # We're only transforming the frame reference, not the detected rods.
                self.original_anatomical_axes = self.anatomical_axes
                # Do NOT modify self.anatomical_axes - keep it as is for correspondence finding

        # Find correspondences
        correspondences = self.find_correspondences()

        if len(correspondences) < 3:
            # Restore original frame fiducials if we transformed them
            if transformed_frame_fiducials is not None:
                self.frame_fiducials = self.original_frame_fiducials
                # Note: anatomical_axes was never modified, so no need to restore

            return FrameRegistrationResult(
                transformation_matrix=np.eye(4),
                fiducial_rods=detected_rods,
                rmse=float("inf"),
                success=False,
                message=f"Insufficient correspondences: {len(correspondences)} found, need at least 3",
            )

        # Compute transformation in the aligned space
        transform_aligned = self.compute_transformation(correspondences)

        if transform_aligned is None:
            # Restore original frame fiducials if we transformed them
            if transformed_frame_fiducials is not None:
                self.frame_fiducials = self.original_frame_fiducials
                # Note: anatomical_axes was never modified, so no need to restore

            return FrameRegistrationResult(
                transformation_matrix=np.eye(4),
                fiducial_rods=original_rods,
                rmse=float("inf"),
                success=False,
                message="Failed to compute transformation",
            )

        # Compose the full transformation if we used coordinate alignment
        if coord_transform is not None:
            # The full transformation is:
            # NIfTI -> Frame = (Frame-aligned -> Frame) @ (NIfTI -> Frame-aligned)
            # where (Frame-aligned -> Frame) is the inverse of coord_transform
            coord_transform_inv = np.linalg.inv(coord_transform)

            # Full transform: NIfTI -> Frame-aligned -> Frame
            transform = coord_transform_inv @ transform_aligned

            print("\n[Registration] Transformation in aligned space:")
            print(np.array2string(transform_aligned, precision=2, suppress_small=True))
            print(
                "\n[Registration] Inverse coordinate transformation (aligned to frame):"
            )
            print(
                np.array2string(
                    coord_transform_inv[:3, :3], precision=2, suppress_small=True
                )
            )

            # Restore original frame fiducials
            self.frame_fiducials = self.original_frame_fiducials
            # Note: anatomical_axes was never modified, so no need to restore
        else:
            transform = transform_aligned

        # Print transformation details
        print("\n[Registration] Final transformation matrix (NIfTI to Frame):")
        print(np.array2string(transform, precision=2, suppress_small=True))

        # Extract rotation and translation
        rotation = transform[:3, :3]
        translation = transform[:3, 3]

        # Check if this is a reflection (negative determinant)
        det = np.linalg.det(rotation)
        print(f"\n[Registration] Transformation determinant: {det:.3f}")
        if det < 0:
            print("[Registration] This is a REFLECTION (includes axis inversions)")
        else:
            print("[Registration] This is a pure ROTATION (no axis inversions)")

        # Calculate rotation angles (in degrees) - note this may not be meaningful for reflections
        try:
            r = Rotation.from_matrix(rotation)
            angles = r.as_euler("xyz", degrees=True)
            angle_msg = f"({angles[0]:.2f}°, {angles[1]:.2f}°, {angles[2]:.2f}°)"
            magnitude_msg = f"{np.linalg.norm(angles):.2f}°"
        except:
            # Rotation.from_matrix fails for reflection matrices
            angle_msg = "N/A (reflection matrix)"
            magnitude_msg = "N/A (reflection matrix)"

        print("\n[Registration] Final transformation components:")
        print(
            f"  Translation: ({translation[0]:.2f}, {translation[1]:.2f}, {translation[2]:.2f}) mm"
        )

        # Show rotation angles with context
        if coord_transform is not None:
            # Extract angles from the aligned transformation for comparison
            try:
                r_aligned = Rotation.from_matrix(transform_aligned[:3, :3])
                angles_aligned = r_aligned.as_euler("xyz", degrees=True)
                print(
                    f"  Rotation in aligned space: ({angles_aligned[0]:.2f}°, {angles_aligned[1]:.2f}°, {angles_aligned[2]:.2f}°)"
                )
                print(
                    "  Note: The final transformation combines axis inversions with the aligned rotation."
                )
                print(
                    "  This results in apparent 180° rotations which are mathematically correct."
                )
            except:
                pass
            print(f"  Final rotation (for reference): {angle_msg}")
        else:
            print(f"  Rotation angles (XYZ): {angle_msg}")
            print(f"  Rotation magnitude: {magnitude_msg}")

        # Calculate registration error (using the registration transform, not the full transform)
        rmse = self.calculate_registration_error(transform, correspondences)

        # If RMSE is high, try alternative A-P assignments
        if rmse > 5.0:
            print(
                f"\n[Registration] RMSE ({rmse:.2f}mm) is high, trying alternative A-P assignments..."
            )
            alternative_correspondences = self._try_alternative_ap_assignments(
                correspondences
            )

            if alternative_correspondences:
                # Recompute transformation with alternative assignments
                transform_alt = self.compute_transformation(
                    alternative_correspondences
                )

                if transform_alt is not None:
                    # Compose with coordinate transform if needed
                    if coord_transform is not None:
                        coord_transform_inv = np.linalg.inv(coord_transform)
                        transform_alt = coord_transform_inv @ transform_alt

                    # Calculate error with alternative assignment
                    rmse_alt = self.calculate_registration_error(
                        transform_alt, alternative_correspondences
                    )

                    print(
                        f"[Registration] Alternative assignment RMSE: {rmse_alt:.2f}mm"
                    )

                    if rmse_alt < rmse:
                        print(
                            f"[Registration] Using alternative assignment (improved RMSE from {rmse:.2f} to {rmse_alt:.2f}mm)"
                        )
                        transform = transform_alt
                        correspondences = alternative_correspondences
                        rmse = rmse_alt
                        self.correspondences = correspondences

        result = FrameRegistrationResult(
            transformation_matrix=transform,
            fiducial_rods=original_rods,  # Return original rods in NIfTI space
            rmse=rmse,
            success=True,
            message=f"Registration successful with {len(correspondences)} correspondences",
        )
        # Store reference to this registration for access to frame fiducials and stats
        result._registration = self
        # Restore original rods for future reference
        self.detected_rods = original_rods

        # Add a method to get a visualization-safe transformation (without reflection)
        # This is only for visualization purposes - the actual transformation is correct
        result._visualization_transform = self._get_visualization_transform(transform)

        return result

    def _get_visualization_transform(self, transform: np.ndarray) -> np.ndarray:
        """
        Get a transformation matrix safe for visualization (determinant = +1).

        If the transformation includes reflections (det = -1), we decompose it
        and return only the rotation+translation part for visualization.

        Args:
            transform: The full transformation matrix (may include reflections)

        Returns:
            A transformation matrix with positive determinant for visualization
        """
        rotation = transform[:3, :3]
        det = np.linalg.det(rotation)

        if det < 0:
            # This is a reflection - for visualization, we can either:
            # 1. Return identity (no rotation) with just translation
            # 2. Flip one axis to make it a proper rotation
            # Let's do option 1 for simplicity
            viz_transform = np.eye(4)
            viz_transform[:3, 3] = transform[:3, 3]  # Keep translation
            print(
                "[Registration] Created visualization-safe transform (removed reflection)"
            )
            return viz_transform
        else:
            return transform

    def find_correspondences(self) -> dict[int, int]:
        """
        Find correspondences between detected and reference rods.
        Uses geometric features to match: vertical vs oblique rods, and their spatial relationships.

        This method doesn't assume any specific orientation of the coordinate system.
        Instead, it uses the geometric pattern of the frame fiducials to determine correspondences.

        Returns:
            Dictionary mapping detected rod indices to frame fiducial indices
        """
        if not self.detected_rods:
            return {}

        # Compute features for all detected rods
        detected_features = []
        for i, rod in enumerate(self.detected_rods):
            start = np.array(rod.bottom_point)
            end = np.array(rod.top_point)
            direction = (end - start) / np.linalg.norm(end - start)
            midpoint = (start + end) / 2
            length = np.linalg.norm(end - start)

            # Determine if rod is vertical or oblique based on Z component
            z_component = abs(direction[2])
            if z_component > 0.9:  # Nearly vertical
                rod_type = "vertical"
            elif 0.4 < z_component < 0.8:  # Oblique
                rod_type = "oblique"
            else:
                rod_type = "horizontal"  # Shouldn't happen for valid fiducials

            detected_features.append(
                {
                    "index": i,
                    "midpoint": midpoint,
                    "direction": direction,
                    "length": length,
                    "type": rod_type,
                    "z_component": z_component,
                    "start": start,
                    "end": end,
                }
            )

        # Separate by type
        vertical_rods = [r for r in detected_features if r["type"] == "vertical"]
        oblique_rods = [r for r in detected_features if r["type"] == "oblique"]

        print(
            f"[Registration] Detected rod types: {len(vertical_rods)} vertical, {len(oblique_rods)} oblique"
        )

        # NEW APPROACH: Use geometric pattern matching instead of assuming X-axis orientation
        # The frame has a specific pattern: each oblique rod connects two vertical rods on the same side
        # We identify sides by finding which vertical rods are connected by oblique rods

        if len(vertical_rods) == 4 and len(oblique_rods) == 2:
            # Find which vertical rods each oblique rod connects to
            side_groups = self._group_rods_by_connectivity(vertical_rods, oblique_rods)

            if len(side_groups) == 2:
                # We have two groups (left and right sides)
                group1, group2 = side_groups

                # Determine which group is left and which is right
                # We'll use the fact that groups should be spatially separated
                # Calculate center of each group
                center1 = np.mean([r["midpoint"] for r in group1], axis=0)
                center2 = np.mean([r["midpoint"] for r in group2], axis=0)

                # Use principal axis to determine left/right
                # The principal axis between the two centers should align with the left-right direction
                lr_axis = center2 - center1
                lr_axis = lr_axis / np.linalg.norm(lr_axis)

                # Project all points onto this axis to determine left/right
                proj1 = np.dot(center1, lr_axis)
                proj2 = np.dot(center2, lr_axis)

                # Assign groups - we'll need to validate this with the registration error
                if proj1 < proj2:
                    left_group = (
                        group2  # Group 2 is on the positive side (left in frame coords)
                    )
                    right_group = group1
                else:
                    left_group = group1
                    right_group = group2

                correspondences = self._assign_correspondences_to_groups(
                    left_group, right_group
                )

                if len(correspondences) == 6:
                    print(
                        "[Registration] Successfully matched all 6 rods using connectivity pattern"
                    )
                    return correspondences

        # FALLBACK: Use spatial clustering if pattern matching fails
        print("[Registration] Using spatial clustering fallback method")

        # Group by spatial proximity using clustering
        all_midpoints = np.array([r["midpoint"] for r in detected_features])
        if len(all_midpoints) >= 6:
            # Use PCA-based separation instead of K-means

            # Simple spatial separation: find the axis with maximum variance
            cov = np.cov(all_midpoints.T)
            eigvals, eigvecs = np.linalg.eigh(cov)
            principal_axis = eigvecs[:, np.argmax(eigvals)]

            # Project onto principal axis
            projections = all_midpoints @ principal_axis
            median_proj = np.median(projections)

            # Separate into two groups
            group1_idx = projections <= median_proj
            group2_idx = projections > median_proj

            group1 = [
                detected_features[i]
                for i in range(len(detected_features))
                if group1_idx[i]
            ]
            group2 = [
                detected_features[i]
                for i in range(len(detected_features))
                if group2_idx[i]
            ]

            print(f"[Registration] Spatial groups: {len(group1)} vs {len(group2)} rods")

            # Separate by type within each group
            group1_vertical = [r for r in group1 if r["type"] == "vertical"]
            group1_oblique = [r for r in group1 if r["type"] == "oblique"]
            group2_vertical = [r for r in group2 if r["type"] == "vertical"]
            group2_oblique = [r for r in group2 if r["type"] == "oblique"]

            correspondences = {}

            # Try to match based on expected pattern (2 vertical + 1 oblique per side)
            if len(group1_vertical) == 2 and len(group1_oblique) == 1:
                # Sort vertical rods by their position along a secondary axis (anterior-posterior)
                # Use the axis perpendicular to both the principal axis and Z
                z_axis = np.array([0, 0, 1])
                secondary_axis = np.cross(principal_axis, z_axis)
                if np.linalg.norm(secondary_axis) > 0.1:
                    secondary_axis = secondary_axis / np.linalg.norm(secondary_axis)
                else:
                    # If principal axis is nearly vertical, use a different approach
                    secondary_axis = np.array([0, 1, 0])

                group1_vertical.sort(
                    key=lambda r: np.dot(r["midpoint"], secondary_axis)
                )
                correspondences[group1_vertical[0]["index"]] = 0  # posterior
                correspondences[group1_vertical[1]["index"]] = 2  # anterior
                correspondences[group1_oblique[0]["index"]] = 1  # oblique
                print("[Registration] Matched group 1 rods")

            if len(group2_vertical) == 2 and len(group2_oblique) == 1:
                # Sort vertical rods
                z_axis = np.array([0, 0, 1])
                secondary_axis = np.cross(principal_axis, z_axis)
                if np.linalg.norm(secondary_axis) > 0.1:
                    secondary_axis = secondary_axis / np.linalg.norm(secondary_axis)
                else:
                    secondary_axis = np.array([0, 1, 0])

                group2_vertical.sort(
                    key=lambda r: np.dot(r["midpoint"], secondary_axis)
                )
                correspondences[group2_vertical[0]["index"]] = 3  # posterior
                correspondences[group2_vertical[1]["index"]] = 5  # anterior
                correspondences[group2_oblique[0]["index"]] = 4  # oblique
                print("[Registration] Matched group 2 rods")

        # If we didn't get all 6, try alternative matching with Hungarian algorithm
        if len(correspondences) < 6 and len(detected_features) >= 6:
            print("[Registration] Trying Hungarian algorithm for matching...")
            from scipy.optimize import linear_sum_assignment

            # Build cost matrix
            n_detected = len(detected_features)
            n_frame = len(self.frame_fiducials)
            cost_matrix = np.zeros((n_detected, n_frame))

            # Calculate spatial median for grouping
            all_x_coords = [r["midpoint"][0] for r in detected_features]
            x_median = np.median(all_x_coords) if all_x_coords else 0

            for i, det_feat in enumerate(detected_features):
                for j, frame_fid in enumerate(self.frame_fiducials):
                    # Check if types match (vertical vs oblique)
                    frame_dir = frame_fid.direction
                    frame_z = abs(frame_dir[2])
                    frame_is_vertical = frame_z > 0.9
                    det_is_vertical = det_feat["type"] == "vertical"

                    if frame_is_vertical != det_is_vertical:
                        cost_matrix[i, j] = 1000  # High penalty for type mismatch
                    else:
                        # Check if sides match - use PCA-based grouping instead
                        frame_left = (
                            frame_fid.midpoint[0] > 100
                        )  # Frame center is at 100
                        det_left = det_feat["midpoint"][0] > x_median

                        if frame_left != det_left:
                            cost_matrix[i, j] = 1000  # High penalty for wrong side
                        else:
                            # Use relative Y position for matching within same side and type
                            y_diff = abs(
                                det_feat["midpoint"][1] - frame_fid.midpoint[1]
                            )
                            cost_matrix[i, j] = y_diff

            # Solve assignment problem
            row_ind, col_ind = linear_sum_assignment(cost_matrix)

            correspondences = {}
            for i, j in zip(row_ind, col_ind):
                if cost_matrix[i, j] < 1000:  # Valid match
                    correspondences[i] = j

            print(
                f"[Registration] Hungarian algorithm matched {len(correspondences)} rods"
            )

        print(f"[Registration] Established {len(correspondences)} correspondences")
        if correspondences:
            for det_idx, frame_idx in correspondences.items():
                print(
                    f"[Registration]   Rod {det_idx} -> {self.frame_fiducials[frame_idx].name}"
                )

        self.correspondences = correspondences
        return correspondences

    def compute_transformation(
        self, correspondences: dict[int, int]
    ) -> Optional[np.ndarray]:
        """
        Compute 4x4 transformation matrix from correspondences using SVD.
        Uses multiple points along each rod for better registration accuracy.

        Args:
            correspondences: Mapping of detected to frame indices

        Returns:
            4x4 transformation matrix or None if failed
        """
        if len(correspondences) < 3:
            return None

        # Extract point pairs - use multiple points along each rod
        detected_points = []
        frame_points = []

        for det_idx, frame_idx in correspondences.items():
            det_rod = self.detected_rods[det_idx]
            frame_fid = self.frame_fiducials[frame_idx]

            # Use raw tracked center points for registration.
            # While refined points (orthogonal sampling) are more consistent with the fitted line,
            # they can introduce systematic bias if the fitted line has even small angular errors.
            # Raw tracked points have natural scatter but average out to better represent the
            # true trajectory during rigid transformation fitting.
            tracked_points = det_rod.center_points.copy()

            # Ensure tracked_points are ordered from superior to inferior (same as frame rods)
            # bottom_point is superior, top_point is inferior (anatomically corrected in detector)
            # Check which end of tracked_points is closer to bottom_point (superior)
            dist_to_bottom_start = np.linalg.norm(
                tracked_points[0] - np.array(det_rod.bottom_point)
            )
            dist_to_bottom_end = np.linalg.norm(
                tracked_points[-1] - np.array(det_rod.bottom_point)
            )

            # If the end is closer to superior (bottom_point), reverse the array
            if dist_to_bottom_end < dist_to_bottom_start:
                tracked_points = tracked_points[::-1]

            # Determine rod type to decide how many points to sample
            # Oblique rods need more points for better registration constraints
            direction = np.array(det_rod.top_point) - np.array(det_rod.bottom_point)
            direction = direction / np.linalg.norm(direction)
            z_component = abs(direction[2])
            is_oblique = 0.4 < z_component < 0.9

            # Use many more points now that tracking is highly accurate (sub-0.1mm RMSE)
            # Oblique rods: 40 points (critical for rotation constraints)
            # Vertical rods: 20 points (sufficient for translation constraints)
            n_sample_points = 40 if is_oblique else 20

            # NOTE: The detector already trims 10% from each end, so tracked_points
            # are already the cleaned middle 80%. Use the FULL range of these points
            # since the tracking is now highly accurate (sub-0.1mm RMSE).
            n_points = len(tracked_points)
            start_idx = 0
            end_idx = n_points

            # Select evenly-spaced indices across the full (already-trimmed) range
            indices = np.linspace(start_idx, end_idx - 1, n_sample_points, dtype=int)

            for idx in indices:
                det_point = tracked_points[idx]
                detected_points.append(det_point)

                # Map this point to frame rod proportionally
                # The detected point at position (idx / n_points) maps to same position on frame rod
                t = (
                    (idx - start_idx) / (end_idx - start_idx)
                    if (end_idx - start_idx) > 0
                    else 0.5
                )
                # Map detected rod range to middle 70% of frame rod (15-85%)
                # This accounts for: (1) detector trimming 10% from each end, and
                # (2) tracking not reaching the true rod endpoints due to CT artifacts
                frame_t = 0.15 + t * 0.70  # Maps [0,1] to [0.15, 0.85]
                frame_point = (
                    1 - frame_t
                ) * frame_fid.start_point + frame_t * frame_fid.end_point
                frame_points.append(frame_point)

        detected_points = np.array(detected_points)
        frame_points = np.array(frame_points)

        print(
            f"[Registration] Using {len(detected_points)} point pairs for transformation"
        )

        # Use deterministic SVD-based registration (Kabsch algorithm)
        transform = self._compute_transform_svd(
            detected_points, frame_points, allow_reflection=True
        )

        self.transformation_matrix = transform
        return transform

    def _compute_transform_svd(
        self,
        source_points: np.ndarray,
        target_points: np.ndarray,
        allow_reflection: bool = True,
    ) -> np.ndarray:
        """
        Compute transformation using SVD (Kabsch algorithm).

        Args:
            source_points: Source point cloud
            target_points: Target point cloud
            allow_reflection: If True, allow reflections (determinant = -1) in the transformation
        """
        # Center the points
        source_center = np.mean(source_points, axis=0)
        target_center = np.mean(target_points, axis=0)

        source_centered = source_points - source_center
        target_centered = target_points - target_center

        # Compute covariance matrix
        H = source_centered.T @ target_centered

        # SVD
        U, S, Vt = np.linalg.svd(H)
        R = Vt.T @ U.T

        # Handle reflection
        if np.linalg.det(R) < 0 and not allow_reflection:
            # Force proper rotation by flipping the smallest singular value
            Vt[-1, :] *= -1
            R = Vt.T @ U.T
        # If allow_reflection is True, we keep R as is, even if det(R) = -1

        # Translation
        t = target_center - R @ source_center

        # Build 4x4 transformation matrix
        transform = np.eye(4)
        transform[:3, :3] = R
        transform[:3, 3] = t

        return transform

    def _apply_transform(self, points: np.ndarray, transform: np.ndarray) -> np.ndarray:
        """Apply 4x4 transformation to points."""
        points_h = np.hstack([points, np.ones((len(points), 1))])
        transformed_h = (transform @ points_h.T).T
        return transformed_h[:, :3]

    def calculate_registration_error(
        self, transform: np.ndarray, correspondences: dict[int, int]
    ) -> float:
        """Calculate RMS registration error with detailed statistics."""
        errors = []
        individual_errors = {}

        print("\n[Registration] Individual rod errors:")
        for det_idx, frame_idx in correspondences.items():
            det_rod = self.detected_rods[det_idx]
            frame_fid = self.frame_fiducials[frame_idx]

            # Transform detected endpoints
            det_bottom = np.array(det_rod.bottom_point)
            det_top = np.array(det_rod.top_point)

            trans_bottom = self._apply_transform(det_bottom.reshape(1, -1), transform)[
                0
            ]
            trans_top = self._apply_transform(det_top.reshape(1, -1), transform)[0]

            # Calculate point-to-line distances
            bottom_dist = self._point_to_line_distance(
                trans_bottom, frame_fid.start_point, frame_fid.direction
            )
            top_dist = self._point_to_line_distance(
                trans_top, frame_fid.start_point, frame_fid.direction
            )

            rod_error = (bottom_dist + top_dist) / 2
            individual_errors[frame_fid.name] = rod_error
            errors.extend([bottom_dist, top_dist])

            print(
                f"  {frame_fid.name}: {rod_error:.2f}mm (bottom: {bottom_dist:.2f}mm, top: {top_dist:.2f}mm)"
            )

        rmse = float(np.sqrt(np.mean(np.square(errors))))

        # Additional statistics
        errors_array = np.array(errors)
        print("\n[Registration] Error statistics:")
        print(f"  RMSE: {rmse:.2f}mm")
        print(f"  Mean error: {np.mean(errors_array):.2f}mm")
        print(f"  Std deviation: {np.std(errors_array):.2f}mm")
        print(f"  Min error: {np.min(errors_array):.2f}mm")
        print(f"  Max error: {np.max(errors_array):.2f}mm")
        print(f"  Median error: {np.median(errors_array):.2f}mm")

        # Store detailed error info
        self.registration_errors = {
            "rmse": rmse,
            "mean": float(np.mean(errors_array)),
            "std": float(np.std(errors_array)),
            "min": float(np.min(errors_array)),
            "max": float(np.max(errors_array)),
            "median": float(np.median(errors_array)),
            "individual": individual_errors,
        }

        return rmse

    def _point_to_line_distance(
        self, point: np.ndarray, line_point: np.ndarray, line_direction: np.ndarray
    ) -> float:
        """Calculate distance from point to line."""
        v = point - line_point
        proj_length = np.dot(v, line_direction)
        closest = line_point + proj_length * line_direction
        return float(np.linalg.norm(point - closest))

    def _group_rods_by_connectivity(
        self, vertical_rods: list[dict], oblique_rods: list[dict]
    ) -> list[list[dict]]:
        """
        Group rods based on their connectivity pattern.
        Each oblique rod connects two vertical rods on the same side.

        Args:
            vertical_rods: List of vertical rod features
            oblique_rods: List of oblique rod features

        Returns:
            List of rod groups (each group contains rods from one side)
        """
        groups = []

        for oblique in oblique_rods:
            # Find the two vertical rods closest to the oblique rod's endpoints
            oblique_start = oblique["start"]
            oblique_end = oblique["end"]

            # Calculate distances from oblique endpoints to all vertical rods
            connected_verticals = []

            for vert in vertical_rods:
                # Calculate minimum distance from oblique endpoints to vertical rod
                vert_start = vert["start"]
                vert_end = vert["end"]

                # Distance from oblique start to vertical rod
                dist1 = self._point_to_line_segment_distance(
                    oblique_start, vert_start, vert_end
                )
                # Distance from oblique end to vertical rod
                dist2 = self._point_to_line_segment_distance(
                    oblique_end, vert_start, vert_end
                )

                min_dist = min(dist1, dist2)
                if min_dist < 20.0:  # Within 20mm is considered connected
                    connected_verticals.append(vert)

            # Create a group with the oblique and its connected verticals
            if len(connected_verticals) == 2:
                group = connected_verticals + [oblique]
                groups.append(group)

        return groups

    def _point_to_line_segment_distance(
        self, point: np.ndarray, seg_start: np.ndarray, seg_end: np.ndarray
    ) -> float:
        """
        Calculate minimum distance from a point to a line segment.

        Args:
            point: Point coordinates
            seg_start: Start of line segment
            seg_end: End of line segment

        Returns:
            Minimum distance from point to line segment
        """
        # Vector from segment start to end
        segment = seg_end - seg_start
        segment_length = np.linalg.norm(segment)

        if segment_length < 1e-6:
            # Degenerate segment
            return np.linalg.norm(point - seg_start)

        segment_dir = segment / segment_length

        # Vector from segment start to point
        to_point = point - seg_start

        # Project onto segment direction
        projection = np.dot(to_point, segment_dir)

        # Clamp to segment bounds
        projection = np.clip(projection, 0, segment_length)

        # Find closest point on segment
        closest = seg_start + projection * segment_dir

        return np.linalg.norm(point - closest)

    def _assign_correspondences_to_groups(
        self, group1: list[dict], group2: list[dict]
    ) -> dict[int, int]:
        """
        Assign frame fiducial indices to detected rods in each group.
        Uses anatomical orientation information if available, otherwise tries both assignments.

        Args:
            group1: First group of rods
            group2: Second group of rods

        Returns:
            Dictionary mapping detected rod indices to frame fiducial indices
        """
        # If we have anatomical orientation information, use it to determine left/right
        if self.anatomical_axes and "left_right" in self.anatomical_axes:
            lr_info = self.anatomical_axes["left_right"]

            # Calculate mean positions of each group along the L-R axis
            group1_center = np.mean([r["midpoint"] for r in group1], axis=0)
            group2_center = np.mean([r["midpoint"] for r in group2], axis=0)

            # Get the L-R axis index (0=X, 1=Y, 2=Z in world coordinates)
            lr_axis = lr_info["axis"]

            # Determine which group is on the left based on anatomical orientation
            # Need to account for the sign of the affine matrix
            sign = lr_info.get("sign", 1)

            if lr_info["increases_to_left"]:
                # Label says axis increases toward left
                if sign > 0:
                    # Positive sign: higher values are more left
                    is_group1_left = group1_center[lr_axis] > group2_center[lr_axis]
                else:
                    # Negative sign: lower values are more left (axis is flipped)
                    is_group1_left = group1_center[lr_axis] < group2_center[lr_axis]
            else:
                # Label says axis increases toward right (R)
                if sign > 0:
                    # Positive sign: lower values are more left
                    is_group1_left = group1_center[lr_axis] < group2_center[lr_axis]
                else:
                    # Negative sign: higher values are more left (axis is flipped)
                    is_group1_left = group1_center[lr_axis] > group2_center[lr_axis]

            if is_group1_left:
                left_group = group1
                right_group = group2
                print(
                    f"[Registration] Using anatomical orientation: group1=left (axis {lr_axis}, label={lr_info['label']}, sign={sign})"
                )
            else:
                left_group = group2
                right_group = group1
                print(
                    f"[Registration] Using anatomical orientation: group2=left (axis {lr_axis}, label={lr_info['label']}, sign={sign})"
                )

            # Create correspondences directly
            return self._create_anatomical_correspondences(left_group, right_group)

        # Fallback to trying both assignments if no anatomical info
        print(
            "[Registration] No anatomical orientation available, trying both assignments..."
        )

        # Try assignment 1: group1=left, group2=right
        corr1 = self._try_assignment(group1, group2, left_first=True)

        # Try assignment 2: group1=right, group2=left
        corr2 = self._try_assignment(group1, group2, left_first=False)

        # Evaluate both assignments by computing a simple error metric
        error1 = self._evaluate_assignment(corr1)
        error2 = self._evaluate_assignment(corr2)

        print(
            f"[Registration] Assignment 1 error: {error1:.2f}, Assignment 2 error: {error2:.2f}"
        )

        # Return the assignment with lower error
        if error1 <= error2:
            print("[Registration] Using assignment 1 (group1=left, group2=right)")
            return corr1
        else:
            print("[Registration] Using assignment 2 (group1=right, group2=left)")
            return corr2

    def _create_anatomical_correspondences(
        self, left_group: list[dict], right_group: list[dict]
    ) -> dict[int, int]:
        """
        Create correspondences using anatomically determined left/right groups.

        Args:
            left_group: Anatomically determined left side rods
            right_group: Anatomically determined right side rods

        Returns:
            Dictionary mapping detected rod indices to frame fiducial indices
        """
        correspondences = {}

        # Process left group
        left_vertical = [r for r in left_group if r["type"] == "vertical"]
        left_oblique = [r for r in left_group if r["type"] == "oblique"]

        if len(left_vertical) == 2:
            # Sort by anterior-posterior position
            if self.anatomical_axes and "anterior_posterior" in self.anatomical_axes:
                ap_info = self.anatomical_axes["anterior_posterior"]
                ap_axis = ap_info["axis"]
                sign = ap_info.get("sign", 1)

                # Sort based on anatomical A-P axis
                left_vertical.sort(key=lambda r: r["midpoint"][ap_axis])

                # Determine which is anterior vs posterior based on orientation and sign
                if ap_info["increases_to_anterior"]:
                    # Label says axis increases toward anterior
                    if sign > 0:
                        # Positive sign: lower values are posterior
                        correspondences[left_vertical[0]["index"]] = 0  # left_posterior
                        correspondences[left_vertical[1]["index"]] = 2  # left_anterior
                    else:
                        # Negative sign: higher values are posterior (axis is flipped)
                        correspondences[left_vertical[1]["index"]] = 0  # left_posterior
                        correspondences[left_vertical[0]["index"]] = 2  # left_anterior
                else:
                    # Label says axis increases toward posterior
                    if sign > 0:
                        # Positive sign: higher values are posterior
                        correspondences[left_vertical[1]["index"]] = 0  # left_posterior
                        correspondences[left_vertical[0]["index"]] = 2  # left_anterior
                    else:
                        # Negative sign: lower values are posterior (axis is flipped)
                        correspondences[left_vertical[0]["index"]] = 0  # left_posterior
                        correspondences[left_vertical[1]["index"]] = 2  # left_anterior
            else:
                # Fallback to Y coordinate
                left_vertical.sort(key=lambda r: r["midpoint"][1])
                correspondences[left_vertical[0]["index"]] = 0  # left_posterior
                correspondences[left_vertical[1]["index"]] = 2  # left_anterior

        if len(left_oblique) == 1:
            correspondences[left_oblique[0]["index"]] = 1  # left_oblique

        # Process right group
        right_vertical = [r for r in right_group if r["type"] == "vertical"]
        right_oblique = [r for r in right_group if r["type"] == "oblique"]

        if len(right_vertical) == 2:
            # Sort by anterior-posterior position
            if self.anatomical_axes and "anterior_posterior" in self.anatomical_axes:
                ap_info = self.anatomical_axes["anterior_posterior"]
                ap_axis = ap_info["axis"]
                sign = ap_info.get("sign", 1)

                # Sort based on anatomical A-P axis
                right_vertical.sort(key=lambda r: r["midpoint"][ap_axis])

                # Determine which is anterior vs posterior based on orientation and sign
                if ap_info["increases_to_anterior"]:
                    # Label says axis increases toward anterior
                    if sign > 0:
                        # Positive sign: lower values are posterior
                        correspondences[right_vertical[0]["index"]] = (
                            3  # right_posterior
                        )
                        correspondences[right_vertical[1]["index"]] = (
                            5  # right_anterior
                        )
                    else:
                        # Negative sign: higher values are posterior (axis is flipped)
                        correspondences[right_vertical[1]["index"]] = (
                            3  # right_posterior
                        )
                        correspondences[right_vertical[0]["index"]] = (
                            5  # right_anterior
                        )
                else:
                    # Label says axis increases toward posterior
                    if sign > 0:
                        # Positive sign: higher values are posterior
                        correspondences[right_vertical[1]["index"]] = (
                            3  # right_posterior
                        )
                        correspondences[right_vertical[0]["index"]] = (
                            5  # right_anterior
                        )
                    else:
                        # Negative sign: lower values are posterior (axis is flipped)
                        correspondences[right_vertical[0]["index"]] = (
                            3  # right_posterior
                        )
                        correspondences[right_vertical[1]["index"]] = (
                            5  # right_anterior
                        )
            else:
                # Fallback to Y coordinate
                right_vertical.sort(key=lambda r: r["midpoint"][1])
                correspondences[right_vertical[0]["index"]] = 3  # right_posterior
                correspondences[right_vertical[1]["index"]] = 5  # right_anterior

        if len(right_oblique) == 1:
            correspondences[right_oblique[0]["index"]] = 4  # right_oblique

        return correspondences

    def _try_assignment(
        self, group1: list[dict], group2: list[dict], left_first: bool
    ) -> dict[int, int]:
        """Try a specific left/right assignment."""
        correspondences = {}

        if left_first:
            left_group = group1
            right_group = group2
        else:
            left_group = group2
            right_group = group1

        # Process left group
        left_vertical = [r for r in left_group if r["type"] == "vertical"]
        left_oblique = [r for r in left_group if r["type"] == "oblique"]

        if len(left_vertical) == 2:
            # Sort by Y coordinate to distinguish anterior/posterior
            left_vertical.sort(key=lambda r: r["midpoint"][1])
            correspondences[left_vertical[0]["index"]] = 0  # left_posterior
            correspondences[left_vertical[1]["index"]] = 2  # left_anterior

        if len(left_oblique) == 1:
            correspondences[left_oblique[0]["index"]] = 1  # left_oblique

        # Process right group
        right_vertical = [r for r in right_group if r["type"] == "vertical"]
        right_oblique = [r for r in right_group if r["type"] == "oblique"]

        if len(right_vertical) == 2:
            # Sort by Y coordinate to distinguish anterior/posterior
            right_vertical.sort(key=lambda r: r["midpoint"][1])
            correspondences[right_vertical[0]["index"]] = 3  # right_posterior
            correspondences[right_vertical[1]["index"]] = 5  # right_anterior

        if len(right_oblique) == 1:
            correspondences[right_oblique[0]["index"]] = 4  # right_oblique

        return correspondences

    def _evaluate_assignment(self, correspondences: dict[int, int]) -> float:
        """
        Evaluate an assignment by computing a simple error metric.
        Uses the sum of distances between detected and expected positions.
        """
        if not correspondences or not self.detected_rods:
            return float("inf")

        total_error = 0.0
        for det_idx, frame_idx in correspondences.items():
            det_rod = self.detected_rods[det_idx]
            frame_fid = self.frame_fiducials[frame_idx]

            # Simple distance between midpoints as error metric
            det_midpoint = (
                np.array(det_rod.bottom_point) + np.array(det_rod.top_point)
            ) / 2
            frame_midpoint = frame_fid.midpoint

            error = np.linalg.norm(det_midpoint - frame_midpoint)
            total_error += error

        return total_error

    def _try_alternative_ap_assignments(
        self, original_correspondences: dict[int, int]
    ) -> Optional[dict[int, int]]:
        """
        Try alternative anterior-posterior assignments by swapping A-P rods within each side.

        This helps when the initial A-P assignment was incorrect, which can lead to
        large registration errors (especially for oblique rods).

        Args:
            original_correspondences: The original correspondence mapping

        Returns:
            Alternative correspondence mapping, or None if not applicable
        """
        if not original_correspondences:
            return None

        # Create reverse mapping (frame_idx -> det_idx)
        reverse_map = {v: k for k, v in original_correspondences.items()}

        # Frame fiducial indices:
        # 0: left_posterior, 1: left_oblique, 2: left_anterior
        # 3: right_posterior, 4: right_oblique, 5: right_anterior

        # Try swapping A-P assignments on both sides
        alternative = original_correspondences.copy()

        # Swap left side A-P if both exist
        if 0 in reverse_map and 2 in reverse_map:
            left_post_det = reverse_map[0]
            left_ant_det = reverse_map[2]

            # Swap the assignments
            alternative[left_post_det] = 2  # Was posterior, now anterior
            alternative[left_ant_det] = 0  # Was anterior, now posterior

            print(
                f"[Registration] Trying alternative: swapping left A-P rods (det {left_post_det} <-> {left_ant_det})"
            )

        # Swap right side A-P if both exist
        if 3 in reverse_map and 5 in reverse_map:
            right_post_det = reverse_map[3]
            right_ant_det = reverse_map[5]

            # Swap the assignments
            alternative[right_post_det] = 5  # Was posterior, now anterior
            alternative[right_ant_det] = 3  # Was anterior, now posterior

            print(
                f"[Registration] Trying alternative: swapping right A-P rods (det {right_post_det} <-> {right_ant_det})"
            )

        # Only return if we actually made changes
        if alternative != original_correspondences:
            return alternative

        return None
