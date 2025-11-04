"""Find high intensity regions in a NIFTI file."""

import sys

import nibabel as nib
import numpy as np


def find_high_intensity_voxels(
    nifti_path: str, threshold: float = 450.0, max_results: int = 10
):
    """Find voxels with intensity above threshold."""
    print(f"Loading {nifti_path}")
    nii = nib.load(nifti_path)
    data = nii.get_fdata()
    affine = nii.affine

    print(f"Data shape: {data.shape}")
    print(f"Finding voxels with intensity > {threshold}")

    # Find high intensity voxels
    high_mask = data > threshold
    high_coords = np.argwhere(high_mask)

    print(f"Found {len(high_coords)} voxels above threshold")

    if len(high_coords) == 0:
        print("No voxels found above threshold!")
        return

    # Sample some random high intensity voxels
    if len(high_coords) > max_results:
        indices = np.random.choice(len(high_coords), max_results, replace=False)
        sample_coords = high_coords[indices]
    else:
        sample_coords = high_coords[:max_results]

    print("\nSample high intensity voxels:")
    for i, voxel in enumerate(sample_coords):
        intensity = data[tuple(voxel)]
        # Convert to world coordinates
        world = affine @ np.append(voxel, 1)
        print(
            f"{i+1}. Voxel: {tuple(voxel)}, Intensity: {intensity:.0f}, World: ({world[0]:.1f}, {world[1]:.1f}, {world[2]:.1f})"
        )


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python find_high_intensity.py <nifti_file> [threshold]")
        sys.exit(1)

    nifti_path = sys.argv[1]
    threshold = float(sys.argv[2]) if len(sys.argv) > 2 else 450.0

    find_high_intensity_voxels(nifti_path, threshold)
