"""Interactive GUI for fiducial detection."""

from pathlib import Path
from typing import Optional, Union

import matplotlib.pyplot as plt
import numpy as np

from ..core.detector import FiducialDetector
from ..core.models import DetectorConfig, FiducialRod
from ..utils.logging import log, reset_timer
from ..visualization import Visualizer as FiducialVisualization


class FiducialDetectorGUI:
    """Interactive GUI wrapper for fiducial detection."""

    def __init__(
        self,
        nifti_path: Union[str, Path],
        config: Optional[DetectorConfig] = None,
        slice_axis: str = "axial",
        output_dir: Optional[Union[str, Path]] = None,
        force_overwrite: bool = False,
    ):
        """
        Initialize GUI detector.

        Args:
            nifti_path: Path to NIFTI file
            config: Detector configuration
            slice_axis: Initial slice view ('axial', 'sagittal', 'coronal')
            output_dir: Custom output directory for saving results (default: <CT_dir>/sframe/)
            force_overwrite: Force overwrite existing files without prompting
        """
        self.detector = FiducialDetector(nifti_path, config)
        self.visualization = FiducialVisualization()

        # Store output preferences
        self.output_dir = Path(output_dir) if output_dir else None
        self.force_overwrite = force_overwrite

        self.slice_axis = slice_axis.lower()
        self.axis_map = {"axial": 2, "sagittal": 0, "coronal": 1}
        self.slice_idx = self.axis_map[self.slice_axis]

        # Current slice
        self.current_slice = self.detector.data.shape[self.slice_idx] // 2

        # State
        self.show_transformed = False
        self.controls = {}
        self.hover_rect = None
        self.slice_slider = None

        # Setup GUI
        self._setup_gui()

    def _setup_gui(self) -> None:
        """Set up the GUI components."""
        self.visualization.setup_figure(self.slice_axis)

        # Add controls
        self.controls = self.visualization.add_controls()

        # Set initial control states from config
        if "threshold" in self.controls:
            self.controls["threshold"].set_val(
                str(int(self.detector.config.intensity_threshold))
            )

        # Connect control callbacks
        self.controls["clear"].on_clicked(self._on_clear)
        self.controls["save"].on_clicked(self._on_save)
        self.controls["threshold"].on_submit(self._on_threshold_change)
        self.controls["register"].on_clicked(self._on_register)
        self.controls["toggle_transform"].on_clicked(self._on_toggle_transform)

        # Connect mouse events
        self.visualization.connect_callback("button_press_event", self._on_click)
        self.visualization.connect_callback("motion_notify_event", self._on_motion)
        self.visualization.connect_callback("scroll_event", self._on_scroll)

        # Add crosshairs
        self.crosshair_h, self.crosshair_v = self.visualization.add_crosshairs()

        # Add info text
        self.coord_text, self.result_text = self.visualization.add_info_text()

        # Add slice slider
        n_slices = self.detector.data.shape[self.slice_idx]
        self.slice_slider = self.visualization.add_slice_slider(
            n_slices, self.current_slice
        )
        if self.slice_slider:
            self.slice_slider.on_changed(self._on_slider_change)

        # Display initial slice
        self._update_slice_display()
        self._update_result_text()
        self._update_register_button()

    def _get_slice_data(self) -> np.ndarray:
        """Get current slice data."""
        if self.slice_axis == "axial":
            return self.detector.data[:, :, self.current_slice].T
        elif self.slice_axis == "sagittal":
            return np.flipud(self.detector.data[self.current_slice, :, :].T)
        else:  # coronal
            return np.flipud(self.detector.data[:, self.current_slice, :].T)

    def _get_aspect_ratio(self) -> float:
        """Calculate aspect ratio for current view."""
        voxel_size = self.detector.voxel_size

        if self.slice_axis == "axial":
            return voxel_size[1] / voxel_size[0]
        elif self.slice_axis == "sagittal":
            return voxel_size[2] / voxel_size[1]
        else:  # coronal
            return voxel_size[2] / voxel_size[0]

    def _display_to_voxel(
        self, x_display: float, y_display: float
    ) -> tuple[int, int, int]:
        """Convert display coordinates to voxel coordinates."""
        x_display = int(round(x_display))
        y_display = int(round(y_display))

        if self.slice_axis == "axial":
            return (x_display, y_display, self.current_slice)
        elif self.slice_axis == "sagittal":
            data_shape = self.detector.data.shape
            return (self.current_slice, x_display, data_shape[2] - 1 - y_display)
        else:  # coronal
            data_shape = self.detector.data.shape
            return (x_display, self.current_slice, data_shape[2] - 1 - y_display)

    def _update_slice_display(self) -> None:
        """Update the slice display."""
        slice_data = self._get_slice_data()
        self.visualization.display_slice(
            slice_data, self.current_slice, self._get_aspect_ratio()
        )
        self._draw_rod_markers()
        self.visualization.update_display()

    def _draw_rod_markers(self) -> None:
        """Draw markers for detected rods on current slice."""
        if not self.detector.fiducial_rods or self.visualization.ax_main is None:
            return

        ax = self.visualization.ax_main
        colors = plt.cm.rainbow(np.linspace(0, 1, len(self.detector.fiducial_rods)))

        for i, rod in enumerate(self.detector.fiducial_rods):
            # Check if rod intersects current slice
            voxels = rod.center_voxels
            slice_voxels = voxels[:, self.slice_idx].astype(int)

            if self.current_slice in slice_voxels:
                # Find point on this slice
                idx = np.where(slice_voxels == self.current_slice)[0]
                if len(idx) > 0:
                    voxel = voxels[idx[0]]

                    # Convert to display coordinates
                    if self.slice_axis == "axial":
                        x, y = voxel[0], voxel[1]
                    elif self.slice_axis == "sagittal":
                        x, y = voxel[1], self.detector.data.shape[2] - 1 - voxel[2]
                    else:  # coronal
                        x, y = voxel[0], self.detector.data.shape[2] - 1 - voxel[2]

                    # Draw hollow marker (transparent center to see underlying data)
                    ax.plot(
                        x,
                        y,
                        "o",
                        markerfacecolor="none",
                        markeredgecolor="white",
                        markeredgewidth=2,
                        markersize=10,
                    )
                    # Label positioned to the right to avoid overlap
                    ax.text(
                        x + 15,
                        y,
                        f"{i+1}",
                        color=colors[i],
                        fontsize=12,
                        fontweight="bold",
                        bbox={
                            "boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.8
                        },
                    )

    def _update_result_text(self) -> None:
        """Update result text display."""
        if self.result_text is None:
            return

        # Determine save location
        if self.output_dir:
            output_dir = self.output_dir
        else:
            ct_dir = self.detector.nifti_path.parent
            output_dir = ct_dir / "sframe"

        # Build detection results text (keep it concise for display)
        if not self.detector.fiducial_rods:
            text = "No rods detected"
        else:
            n_rods = len(self.detector.fiducial_rods)
            lengths = [rod.length_mm for rod in self.detector.fiducial_rods]
            rmses = [rod.rmse_mm for rod in self.detector.fiducial_rods]

            text = f"Detected {n_rods} rod(s)\n"
            text += f"Lengths: {', '.join(f'{l:.1f}' for l in lengths)} mm\n"
            text += f"Mean RMSE: {np.mean(rmses):.2f} mm"

            if (
                self.detector.registration_result
                and self.detector.registration_result.success
            ):
                text += f"\nReg. RMSE: {self.detector.registration_result.rmse:.2f} mm"

        self.result_text.set_text(text)

        # Display save location in the coordinate text area (bottom info panel)
        if self.coord_text:
            # Use shorter path for display
            save_path_display = str(output_dir.resolve())
            if len(save_path_display) > 60:
                # Shorten long paths
                save_path_display = f"...{save_path_display[-57:]}"
            save_info = f"Save location: {save_path_display}"

            # Get existing coordinate text if any
            existing_text = self.coord_text.get_text()
            if existing_text and not existing_text.startswith("Save location:"):
                # Preserve coordinate info, add save location
                self.coord_text.set_text(f"{save_info}\n{existing_text}")
            elif not existing_text or existing_text.startswith("Save location:"):
                # Just show save location
                self.coord_text.set_text(save_info)

    def _update_register_button(self) -> None:
        """Update register button state."""
        if "register" in self.controls:
            # Enable if we have at least 3 rods
            enabled = len(self.detector.fiducial_rods) >= 3
            self.controls["register"].ax.set_alpha(1.0 if enabled else 0.3)
            self.controls["register"].eventson = enabled

    def _on_click(self, event) -> None:
        """Handle mouse click events."""
        if event.inaxes != self.visualization.ax_main:
            return

        if event.button != 1:  # Left click only
            return

        if event.xdata is None or event.ydata is None:
            return

        # Don't allow detection if registration has been completed
        if self.detector.registration_result:
            log("GUI", "Clear data first before detecting new fiducials")
            return

        # Convert to voxel coordinates
        voxel_coords = self._display_to_voxel(event.xdata, event.ydata)

        # Validate coordinates are within bounds
        i, j, k = voxel_coords
        if not (
            0 <= i < self.detector.data.shape[0]
            and 0 <= j < self.detector.data.shape[1]
            and 0 <= k < self.detector.data.shape[2]
        ):
            log("GUI", f"Click coordinates out of bounds: {voxel_coords}")
            return

        # Reset timer for this detection
        reset_timer()

        log("GUI", f"Click detected at voxel: {voxel_coords}")
        log("GUI", f"Intensity at click: {self.detector.data[voxel_coords]:.0f}")
        log("GUI", f"Current threshold: {self.detector.config.intensity_threshold}")

        # Show processing indicator
        if self.result_text:
            self.result_text.set_text("Processing... Please wait")
            self.visualization.fig.canvas.draw_idle()
            self.visualization.fig.canvas.flush_events()  # Force update

        # Single rod detection only
        try:
            log("GUI", "Starting single rod detection...")
            rod = self.detector.detect_from_click(voxel_coords)
            log(
                "GUI",
                f"Detected rod: {rod.length_mm:.1f} mm, RMSE: {rod.rmse_mm:.2f} mm",
            )
        except Exception as e:
            log("GUI", f"Rod detection failed: {e}")
            import traceback

            traceback.print_exc()

        log("GUI", "Updating displays...")

        # Update displays
        self._update_slice_display()
        self._update_result_text()
        self._update_register_button()
        self._update_3d_plot()

        log("GUI", "Click handling complete")

    def _on_motion(self, event) -> None:
        """Handle mouse motion events."""
        if event.inaxes != self.visualization.ax_main:
            if self.crosshair_h:
                self.crosshair_h.set_visible(False)
                self.crosshair_v.set_visible(False)
            if self.coord_text:
                self.coord_text.set_text("")
            if self.hover_rect:
                try:
                    self.hover_rect.set_visible(False)
                    if self.hover_rect in self.visualization.ax_main.patches:
                        self.visualization.ax_main.patches.remove(self.hover_rect)
                except:
                    pass
                self.hover_rect = None
            return

        # Update crosshairs
        if self.crosshair_h and self.crosshair_v:
            self.visualization.update_crosshairs(
                event.xdata, event.ydata, self.crosshair_h, self.crosshair_v
            )

        # Update hover region visualization (only if no registration)
        if event.xdata is not None and event.ydata is not None:
            # Get current voxel position
            voxel_coords = self._display_to_voxel(event.xdata, event.ydata)

            # Only show region rectangle if no registration has been done
            if not self.detector.registration_result:
                # Calculate region size in display coordinates
                region_voxels = (
                    self.detector.config.region_size_mm / self.detector.voxel_size[0],
                    self.detector.config.region_size_mm / self.detector.voxel_size[1],
                )

                # Check peak intensity in the region
                peak_intensity = 0
                region_color = "red"  # Default color

                try:
                    # Extract small region around cursor
                    region_size_voxels = int(self.detector.region_size_voxels)
                    i, j, k = voxel_coords

                    # Calculate bounds
                    mins = np.maximum(
                        [
                            i - region_size_voxels,
                            j - region_size_voxels,
                            k - region_size_voxels,
                        ],
                        0,
                    )
                    maxs = np.minimum(
                        [
                            i + region_size_voxels + 1,
                            j + region_size_voxels + 1,
                            k + region_size_voxels + 1,
                        ],
                        self.detector.data.shape,
                    )

                    if np.all(maxs > mins):
                        region = self.detector.data[
                            mins[0] : maxs[0], mins[1] : maxs[1], mins[2] : maxs[2]
                        ]
                        peak_intensity = float(region.max())

                        # Change color to green if peak exceeds threshold
                        if peak_intensity >= self.detector.config.intensity_threshold:
                            region_color = "green"
                except:
                    pass

                # Remove old rectangle
                if self.hover_rect:
                    try:
                        self.hover_rect.set_visible(False)
                        if self.hover_rect in self.visualization.ax_main.patches:
                            self.visualization.ax_main.patches.remove(self.hover_rect)
                    except:
                        pass
                    self.hover_rect = None

                # Create new rectangle
                from matplotlib.patches import Rectangle

                rect_width = region_voxels[0] * 2
                rect_height = region_voxels[1] * 2
                self.hover_rect = Rectangle(
                    (event.xdata - region_voxels[0], event.ydata - region_voxels[1]),
                    rect_width,
                    rect_height,
                    fill=False,
                    edgecolor=region_color,
                    linewidth=1.5,
                    linestyle="--",
                    alpha=0.8,
                )
                self.visualization.ax_main.add_patch(self.hover_rect)
            else:
                # Remove rectangle if registration exists
                if self.hover_rect:
                    try:
                        self.hover_rect.set_visible(False)
                        if self.hover_rect in self.visualization.ax_main.patches:
                            self.visualization.ax_main.patches.remove(self.hover_rect)
                    except:
                        pass
                    self.hover_rect = None

            # Update coordinate text with peak info or transformed coords
            if self.coord_text:
                # Validate coordinates before accessing data
                i, j, k = voxel_coords
                if (
                    0 <= i < self.detector.data.shape[0]
                    and 0 <= j < self.detector.data.shape[1]
                    and 0 <= k < self.detector.data.shape[2]
                ):
                    world_coords = self.detector.affine @ np.append(voxel_coords, 1)
                    value = self.detector.data[voxel_coords]

                    # Format coordinates horizontally for better use of space
                    text = "═══ Cursor Position ═══\n"
                    text += f"Voxel: ({i:3d}, {j:3d}, {k:3d})  |  "
                    text += f"World (mm): X={world_coords[0]:7.1f}  Y={world_coords[1]:7.1f}  Z={world_coords[2]:7.1f}\n"

                    # If registration exists, show transformed coordinates
                    if (
                        self.detector.registration_result
                        and self.detector.registration_result.success
                    ):
                        # Transform to frame space
                        world_point = world_coords[:3]
                        world_h = np.append(world_point, 1)
                        frame_coords = (
                            self.detector.registration_result.transformation_matrix
                            @ world_h
                        )[:3]
                        text += f"Frame (mm): X={frame_coords[0]:7.1f}  Y={frame_coords[1]:7.1f}  Z={frame_coords[2]:7.1f}\n"

                    text += f"Intensity: {value:6.0f}"

                    # Add peak/region info only when no registration
                    if not self.detector.registration_result:
                        if "peak_intensity" in locals() and peak_intensity > 0:
                            text += f"  |  Peak in Region: {peak_intensity:.0f}"
                        text += (
                            f"  |  Region Size: {self.detector.config.region_size_mm}mm"
                        )

                    self.coord_text.set_text(text)
                else:
                    self.coord_text.set_text("Out of bounds")

        self.visualization.fig.canvas.draw_idle()

    def _on_scroll(self, event) -> None:
        """Handle scroll events."""
        if event.button == "up":
            self.current_slice = min(
                self.current_slice + 1, self.detector.data.shape[self.slice_idx] - 1
            )
        elif event.button == "down":
            self.current_slice = max(self.current_slice - 1, 0)

        # Update slider to match
        if self.slice_slider:
            self.slice_slider.set_val(self.current_slice)

        self._update_slice_display()

    def _on_slider_change(self, val) -> None:
        """Handle slider value changes."""
        new_slice = int(val)
        if new_slice != self.current_slice:
            self.current_slice = new_slice
            self._update_slice_display()

    def _on_clear(self, event) -> None:
        """Handle clear button click."""
        self.detector.clear_detections()
        self.show_transformed = False

        if "toggle_transform" in self.controls:
            self.controls["toggle_transform"].ax.set_visible(False)

        self._update_slice_display()
        self._update_result_text()
        self._update_register_button()
        self._update_3d_plot()

    def _save_registration_only(self, filepath: Path) -> None:
        """Save only registration results to JSON file."""
        import json
        from datetime import datetime

        if not self.detector.registration_result:
            return

        # Get registration dict and remove fiducial_rods
        reg_dict = self.detector.registration_result.to_dict()
        reg_dict.pop("fiducial_rods", None)  # Remove fiducial_rods data

        reg_data = {
            "nifti_file": str(self.detector.nifti_path),
            "registration_time": datetime.now().isoformat(),
            "frame_type": "leksell",  # Could be made configurable
            "registration": reg_dict,
        }

        # Add detailed registration info if available
        if hasattr(self.detector.registration_result, "_registration"):
            reg = self.detector.registration_result._registration
            if hasattr(reg, "registration_errors"):
                reg_data["registration_errors"] = reg.registration_errors
            if hasattr(reg, "rod_assignments"):
                reg_data["rod_assignments"] = reg.rod_assignments

        with open(filepath, "w") as f:
            json.dump(reg_data, f, indent=2)

    def _on_save(self, event) -> None:
        """Handle save button click."""
        if not self.detector.fiducial_rods:
            log("GUI", "No rods detected to save")
            return

        # Determine output directory
        if self.output_dir:
            output_dir = self.output_dir
        else:
            # Default: Create sframe directory in CT data location
            ct_dir = self.detector.nifti_path.parent
            output_dir = ct_dir / "sframe"

        # Create output directory if it doesn't exist
        output_dir.mkdir(parents=True, exist_ok=True)

        # Determine filenames based on force_overwrite flag
        from datetime import datetime

        if self.force_overwrite:
            # When forcing overwrite, delete existing files and create new ones with updated timestamp
            existing_fiducials = list(output_dir.glob("frame_fiducials_*.json"))
            existing_registration = list(output_dir.glob("frame_registration_*.json"))

            # Delete existing files
            for f in existing_fiducials:
                try:
                    f.unlink()
                    log("GUI", f"Deleted existing file: {f.name}")
                except Exception as e:
                    log("GUI", f"Warning: Could not delete {f.name}: {e}")

            for f in existing_registration:
                try:
                    f.unlink()
                    log("GUI", f"Deleted existing file: {f.name}")
                except Exception as e:
                    log("GUI", f"Warning: Could not delete {f.name}: {e}")

            # Create new files with current timestamp
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            fiducials_file = output_dir / f"frame_fiducials_{timestamp}.json"
            registration_file = (
                output_dir / f"frame_registration_{timestamp}.json"
                if self.detector.registration_result
                else None
            )

        else:
            # Normal mode: always create new files with timestamp
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            fiducials_file = output_dir / f"frame_fiducials_{timestamp}.json"
            registration_file = (
                output_dir / f"frame_registration_{timestamp}.json"
                if self.detector.registration_result
                else None
            )

            # This should not happen since we check before launching GUI, but keep as safety
            existing = list(output_dir.glob("frame_fiducials_*.json")) + list(
                output_dir.glob("frame_registration_*.json")
            )
            if existing:
                log("GUI", f"Error: Existing files found in {output_dir}")
                log("GUI", "Use --force/-f flag to overwrite existing files")
                return

        try:
            self.detector.save_results(fiducials_file)
            log("GUI", f"Saved fiducials to: {fiducials_file}")

            # Save registration if available
            if self.detector.registration_result and registration_file:
                self._save_registration_only(registration_file)
                log("GUI", f"Saved registration to: {registration_file}")

            # Display full save path for clarity
            log("GUI", f"Data saved to: {output_dir.resolve()}")

        except Exception as e:
            log("GUI", f"Save failed: {e}")

    def _on_threshold_change(self, text) -> None:
        """Handle threshold change."""
        try:
            new_threshold = float(text)
            if new_threshold > 0:
                self.detector.config.intensity_threshold = new_threshold
                log("GUI", f"Threshold changed to: {new_threshold}")
        except ValueError:
            log("GUI", f"Invalid threshold: {text}")

    def _on_register(self, event) -> None:
        """Handle register button click."""
        if len(self.detector.fiducial_rods) < 3:
            log("GUI", "Need at least 3 rods for registration")
            return

        try:
            result = self.detector.register_to_frame()

            if result.success:
                log("GUI", f"Registration successful! RMSE: {result.rmse:.2f} mm")
                self.show_transformed = True

                # Show toggle button
                if "toggle_transform" in self.controls:
                    self.controls["toggle_transform"].ax.set_visible(True)
                    self.controls["toggle_transform"].label.set_text("Show Original")

                # Update displays
                self._update_result_text()
                # Pass frame fiducials if available
                frame_fiducials = None
                if hasattr(result, "_registration") and hasattr(
                    result._registration, "frame_fiducials"
                ):
                    frame_fiducials = result._registration.frame_fiducials
                self.visualization.plot_registration_result(
                    result, reference_frame=frame_fiducials
                )
                self.visualization.update_display()  # Force canvas refresh

                # Autosave registration data after successful registration
                self._autosave_registration_data()
            else:
                log("GUI", f"Registration failed: {result.message}")
                self._update_result_text()  # Update text even on failure

        except Exception as e:
            log("GUI", f"Registration error: {e}")
            self._update_result_text()  # Update text even on error

    def _autosave_registration_data(self) -> None:
        """Autosave registration data to a hidden file after successful registration."""
        if (
            not self.detector.registration_result
            or not self.detector.registration_result.success
        ):
            return

        try:
            import json
            from datetime import datetime

            # Always save in the same directory as the loaded NIfTI file
            nifti_dir = self.detector.nifti_path.parent

            # Save to hidden autosave file in NIfTI directory
            autosave_path = nifti_dir / ".framereg_autosave.json"

            # Prepare registration data
            reg_dict = self.detector.registration_result.to_dict()
            reg_dict.pop("fiducial_rods", None)  # Remove fiducial_rods data

            reg_data = {
                "nifti_file": str(self.detector.nifti_path),
                "registration_time": datetime.now().isoformat(),
                "frame_type": "leksell",
                "registration": reg_dict,
            }

            # Add detailed registration info if available
            if hasattr(self.detector.registration_result, "_registration"):
                reg = self.detector.registration_result._registration
                if hasattr(reg, "registration_errors"):
                    reg_data["registration_errors"] = reg.registration_errors
                if hasattr(reg, "rod_assignments"):
                    reg_data["rod_assignments"] = reg.rod_assignments

            # Save data
            with open(autosave_path, "w") as f:
                json.dump(reg_data, f, indent=2)

            log("GUI", f"Autosaved registration data to: {autosave_path}")

        except Exception as e:
            log("GUI", f"Warning: Failed to autosave registration data: {e}")

    def _on_toggle_transform(self, event) -> None:
        """Toggle between original and transformed views."""
        self.show_transformed = not self.show_transformed

        if "toggle_transform" in self.controls:
            label = "Show Transformed" if not self.show_transformed else "Show Original"
            self.controls["toggle_transform"].label.set_text(label)

        self._update_3d_plot()

    def _update_3d_plot(self) -> None:
        """Update the 3D visualization."""
        if not self.detector.fiducial_rods:
            self.visualization.ax_3d.clear()
            self.visualization.ax_3d.set_title("No Rods Detected")
            self.visualization.update_display()
            return

        if self.show_transformed and self.detector.registration_result:
            # Pass frame fiducials if available
            frame_fiducials = None
            if hasattr(self.detector.registration_result, "_registration"):
                reg = self.detector.registration_result._registration
                if hasattr(reg, "frame_fiducials"):
                    frame_fiducials = reg.frame_fiducials
            self.visualization.plot_registration_result(
                self.detector.registration_result, reference_frame=frame_fiducials
            )
        else:
            # Also show frame fiducials in original view if registration exists
            frame_fiducials = None
            if self.detector.registration_result and hasattr(
                self.detector.registration_result, "_registration"
            ):
                reg = self.detector.registration_result._registration
                if hasattr(reg, "frame_fiducials"):
                    frame_fiducials = reg.frame_fiducials
            self.visualization.plot_rods_3d(
                self.detector.fiducial_rods, frame_fiducials=frame_fiducials
            )

        self.visualization.update_display()

    def run(self) -> list[FiducialRod]:
        """
        Run the interactive detector.

        Returns:
            List of detected fiducial rods
        """
        self.visualization.show()
        return self.detector.fiducial_rods


def main():
    """Main entry point for GUI."""
    import argparse
    import sys
    from pathlib import Path

    # Try to set an interactive matplotlib backend
    import matplotlib

    try:
        import PyQt5

        matplotlib.use("Qt5Agg")
    except ImportError:
        try:
            import tkinter

            matplotlib.use("TkAgg")
        except ImportError:
            print("Warning: No interactive matplotlib backend available.")
            print("Install PyQt5 or tkinter for GUI support:")
            print("  pip install PyQt5")
            print("  or: sudo apt install python3-tk (on Linux)")
            sys.exit(1)

    # Parse arguments
    parser = argparse.ArgumentParser(
        description="Interactive fiducial rod detector for Leksell stereotactic frames",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage
  leksell-gui scan.nii.gz

  # Specify view and threshold
  leksell-gui scan.nii.gz --axis sagittal --threshold 500
        """,
    )

    parser.add_argument("nifti_file", type=Path, help="Path to NIFTI file")

    parser.add_argument(
        "--axis",
        choices=["axial", "sagittal", "coronal"],
        default="axial",
        help="Anatomical view (default: axial)",
    )

    parser.add_argument(
        "--flip-lr", action="store_true", help="Flip left-right in display"
    )

    parser.add_argument(
        "--region-size",
        type=float,
        default=3.0,
        help="Region size in mm for sampling (default: 3.0)",
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=500,
        help="Intensity threshold in HU (default: 500)",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Custom output directory for saving results (default: <CT_dir>/sframe/)",
    )

    parser.add_argument(
        "-f",
        "--force",
        action="store_true",
        help="Force overwrite existing files without prompting",
    )

    args = parser.parse_args()

    # Validate file exists
    if not args.nifti_file.exists():
        print(f"Error: File not found: {args.nifti_file}")
        sys.exit(1)

    # Check for existing files if not forcing overwrite
    if not args.force:
        if args.output_dir:
            output_dir = args.output_dir
        else:
            output_dir = args.nifti_file.parent / "sframe"

        if output_dir.exists():
            existing_fiducials = list(output_dir.glob("frame_fiducials_*.json"))
            existing_registration = list(output_dir.glob("frame_registration_*.json"))

            if existing_fiducials or existing_registration:
                print(f"\nError: Existing fiducial data found in {output_dir}")
                print("\nExisting files:")
                for f in existing_fiducials[:3]:
                    print(f"  - {f.name}")
                if len(existing_fiducials) > 3:
                    print(
                        f"  ... and {len(existing_fiducials) - 3} more fiducial files"
                    )

                for f in existing_registration[:3]:
                    print(f"  - {f.name}")
                if len(existing_registration) > 3:
                    print(
                        f"  ... and {len(existing_registration) - 3} more registration files"
                    )

                print("\nTo overwrite existing files, use the -f/--force flag:")
                print(f"  leksell-gui {args.nifti_file} --output-dir {output_dir} -f")
                print("\nOr specify a different output directory with --output-dir")
                sys.exit(1)

    # Create configuration
    config = DetectorConfig(
        region_size_mm=args.region_size,
        intensity_threshold=args.threshold,
        flip_lr=args.flip_lr,
    )

    print(f"Loading NIFTI file: {args.nifti_file}")
    print("Configuration:")
    print(f"  - View: {args.axis}")
    print(f"  - Threshold: {config.intensity_threshold} HU")
    print(f"  - Region size: {config.region_size_mm} mm")
    print("\nStarting interactive detector...")
    print("Instructions:")
    print("  - Left click: Detect single rod")
    print("  - Scroll: Change slice")
    print("  - q: Quit")

    # Create and run GUI
    gui = FiducialDetectorGUI(
        args.nifti_file,
        config=config,
        slice_axis=args.axis,
        output_dir=args.output_dir,
        force_overwrite=args.force,
    )

    rods = gui.run()
    print(f"\nDetection complete. Found {len(rods)} fiducial rod(s).")


if __name__ == "__main__":
    main()
