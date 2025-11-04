"""Visualization components for fiducial detection."""

from typing import Callable, Optional

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.widgets import Button, TextBox
from mpl_toolkits.mplot3d import Axes3D

from ..core.models import FiducialRod, FrameRegistrationResult


class FiducialVisualization:
    """Handles visualization for fiducial detection results."""

    def __init__(self, figsize: tuple[int, int] = (16, 10)):
        """Initialize visualization components."""
        self.figsize = figsize
        self.fig: Optional[Figure] = None
        self.ax_main: Optional[Axes] = None
        self.ax_3d: Optional[Axes3D] = None
        self.callbacks = {}

    def setup_figure(self, slice_axis: str = "axial") -> Figure:
        """Set up the main figure with 2D and 3D views."""
        self.fig = plt.figure(figsize=self.figsize)

        # Adjust layout to maximize vertical space for main image
        # Main 2D view (left side, reduced height to make room for slider and info panel)
        self.ax_main = self.fig.add_axes(
            [0.05, 0.30, 0.45, 0.65]
        )  # [left, bottom, width, height]
        self.ax_main.set_aspect("equal")

        # 3D view (right side)
        self.ax_3d = self.fig.add_axes([0.52, 0.20, 0.45, 0.70], projection="3d")

        # Slice slider (below main view)
        self.ax_slider = self.fig.add_axes(
            [0.05, 0.22, 0.45, 0.03]
        )  # Slider below main view

        # Coordinate info panel (below slider, spread horizontally)
        self.ax_info = self.fig.add_axes([0.05, 0.05, 0.45, 0.15])  # Panel below slider
        self.ax_info.axis("off")  # Hide axes
        self.ax_info.set_facecolor("none")  # Transparent background

        # Title
        self.fig.suptitle(
            f"Fiducial Rod Detection - {slice_axis.capitalize()} View",
            fontsize=14,
            fontweight="bold",
        )

        return self.fig

    def add_slice_slider(self, n_slices: int, initial_slice: int = None) -> "Slider":
        """Add a slider for navigating through slices."""
        from matplotlib.widgets import Slider

        if not hasattr(self, "ax_slider"):
            return None

        if initial_slice is None:
            initial_slice = n_slices // 2

        slider = Slider(
            self.ax_slider,
            "Axial Slice",
            0,
            n_slices - 1,
            valinit=initial_slice,
            valstep=1,
            valfmt=f"%d / {n_slices-1}",
            color="steelblue",
        )

        return slider

    def add_controls(self) -> dict:
        """Add interactive controls to the figure."""

        controls = {}

        # Clear button
        ax_clear = plt.axes([0.05, 0.02, 0.08, 0.04])
        controls["clear"] = Button(ax_clear, "Clear All")

        # Save button
        ax_save = plt.axes([0.14, 0.02, 0.08, 0.04])
        controls["save"] = Button(ax_save, "Save")

        # Threshold textbox
        ax_threshold = plt.axes([0.28, 0.02, 0.06, 0.04])
        controls["threshold"] = TextBox(ax_threshold, "Threshold:", initial="500")

        # Register frame button
        ax_register = plt.axes([0.40, 0.02, 0.10, 0.04])
        controls["register"] = Button(ax_register, "Register Frame")

        # Transform toggle button
        ax_toggle = plt.axes([0.55, 0.02, 0.12, 0.04])
        controls["toggle_transform"] = Button(ax_toggle, "Show Original")
        ax_toggle.set_visible(False)  # Hidden initially

        # Instructions
        self.fig.text(
            0.70,
            0.02,
            "Left click: Detect rod | Scroll: Change slice",
            fontsize=8,
            ha="left",
        )

        return controls

    def display_slice(
        self, slice_data: np.ndarray, slice_num: int, aspect_ratio: float = 1.0
    ) -> None:
        """Display a 2D slice in the main axes."""
        if self.ax_main is None:
            return

        self.ax_main.clear()
        self.ax_main.imshow(
            slice_data,
            cmap="gray",
            aspect=aspect_ratio,
            interpolation="bilinear",
            origin="lower",
        )
        self.ax_main.set_title(f"Slice {slice_num}")

    def add_crosshairs(self) -> tuple:
        """Add crosshair overlays to the main view."""
        if self.ax_main is None:
            return None, None

        xlim = self.ax_main.get_xlim()
        ylim = self.ax_main.get_ylim()
        h_line = self.ax_main.plot(xlim, [0, 0], "g-", alpha=0.5, visible=False)[0]
        v_line = self.ax_main.plot([0, 0], ylim, "g-", alpha=0.5, visible=False)[0]

        return h_line, v_line

    def update_crosshairs(self, x: float, y: float, h_line, v_line) -> None:
        """Update crosshair positions."""
        if h_line is not None and v_line is not None:
            h_line.set_ydata([y, y])
            v_line.set_xdata([x, x])
            h_line.set_visible(True)
            v_line.set_visible(True)

    def add_info_text(self) -> tuple:
        """Add text overlays for coordinates and results."""
        if self.ax_main is None:
            return None, None

        # Coordinate text - in dedicated info panel below main view
        if hasattr(self, "ax_info"):
            coord_text = self.ax_info.text(
                0.5,
                0.5,
                "",
                transform=self.ax_info.transAxes,
                verticalalignment="center",
                horizontalalignment="center",
                fontsize=10,
                family="monospace",
                bbox={
                    "boxstyle": "round,pad=0.5",
                    "facecolor": "wheat",
                    "edgecolor": "black",
                    "linewidth": 1,
                    "alpha": 0.98,
                },
            )
        else:
            # Fallback to main axes if info panel doesn't exist
            coord_text = self.ax_main.text(
                0.02,
                0.98,
                "",
                transform=self.ax_main.transAxes,
                verticalalignment="top",
                fontsize=9,
                bbox={
                    "boxstyle": "round,pad=0.5",
                    "facecolor": "wheat",
                    "edgecolor": "black",
                    "linewidth": 0.5,
                    "alpha": 0.95,
                },
            )

        # Results text (top-right of main axes, since bottom is now occupied by info panel)
        result_text = self.ax_main.text(
            0.98,
            0.98,
            "",
            transform=self.ax_main.transAxes,
            verticalalignment="top",
            horizontalalignment="right",
            fontsize=9,
            bbox={"boxstyle": "round", "facecolor": "lightblue", "alpha": 0.9},
        )

        return coord_text, result_text

    def plot_rods_3d(
        self,
        rods: list[FiducialRod],
        show_points: bool = True,
        title: str = "Fitted Fiducial Rods",
        frame_fiducials: Optional[list] = None,
    ) -> None:
        """Plot fiducial rods in 3D view with optional reference frame."""
        if self.ax_3d is None or not rods:
            return

        self.ax_3d.clear()
        self.ax_3d.set_title(title)

        # Plot reference frame fiducials if provided (faded background)
        if frame_fiducials:
            for fid in frame_fiducials:
                self.ax_3d.plot(
                    [fid.start_point[0], fid.end_point[0]],
                    [fid.start_point[1], fid.end_point[1]],
                    [fid.start_point[2], fid.end_point[2]],
                    "gray",
                    linewidth=2,
                    alpha=0.2,
                    linestyle="--",
                )

                mid = (fid.start_point + fid.end_point) / 2
                self.ax_3d.text(
                    mid[0],
                    mid[1],
                    mid[2],
                    fid.name.split("_")[-1][:3],
                    fontsize=6,
                    color="gray",
                    alpha=0.5,
                )

        # Use different colors for each rod
        colors = plt.cm.rainbow(np.linspace(0, 1, len(rods)))

        for i, rod in enumerate(rods):
            bottom = np.array(rod.bottom_point)
            top = np.array(rod.top_point)
            center = (bottom + top) / 2
            color = colors[i]

            # Plot ALL tracked center points (raw trajectory)
            if (
                show_points
                and hasattr(rod, "center_points")
                and rod.center_points is not None
            ):
                points = rod.center_points
                # Show ALL points, not just 20 sampled ones
                self.ax_3d.scatter(
                    points[:, 0],
                    points[:, 1],
                    points[:, 2],
                    c=[color],
                    s=10,
                    alpha=0.6,
                    label=f"Rod {i+1} ({rod.length_mm:.1f}mm, {len(points)} pts, RMSE={rod.rmse_mm:.2f}mm)",
                )

                # Draw fitted 3D line through the points
                if hasattr(rod, "line_params") and rod.line_params is not None:
                    line_center = np.array(rod.line_params["center"])
                    line_direction = np.array(rod.line_params["direction"])
                    min_t = rod.line_params["min_t"]
                    max_t = rod.line_params["max_t"]

                    # Calculate line endpoints
                    line_start = line_center + min_t * line_direction
                    line_end = line_center + max_t * line_direction

                    # Draw the fitted line
                    self.ax_3d.plot(
                        [line_start[0], line_end[0]],
                        [line_start[1], line_end[1]],
                        [line_start[2], line_end[2]],
                        color=color,
                        linewidth=2,
                        linestyle="--",
                        alpha=0.9,
                        label=f"Fitted line {i+1}",
                    )
            else:
                # Fallback: plot straight line from endpoints if no tracked points
                self.ax_3d.plot(
                    [bottom[0], top[0]],
                    [bottom[1], top[1]],
                    [bottom[2], top[2]],
                    color=color,
                    linewidth=3,
                    alpha=0.8,
                    label=f"Rod {i+1} ({rod.length_mm:.1f}mm)",
                )

            # Mark trimmed endpoints (used for registration) - small markers
            self.ax_3d.scatter(
                [bottom[0]],
                [bottom[1]],
                [bottom[2]],
                c=[color],
                s=30,
                marker="o",
                edgecolors="white",
                linewidths=1,
                alpha=0.7,
                label=f"Trimmed endpoints {i+1}" if i == 0 else "",
            )
            self.ax_3d.scatter(
                [top[0]],
                [top[1]],
                [top[2]],
                c=[color],
                s=30,
                marker="s",
                edgecolors="white",
                linewidths=1,
                alpha=0.7,
            )

            # Mark true detected endpoints (full rod length) - large diamond markers
            if hasattr(rod, "true_bottom_point") and rod.true_bottom_point is not None:
                true_bottom = np.array(rod.true_bottom_point)
                true_top = np.array(rod.true_top_point)
                self.ax_3d.scatter(
                    [true_bottom[0]],
                    [true_bottom[1]],
                    [true_bottom[2]],
                    c=[color],
                    s=100,
                    marker="D",
                    edgecolors="black",
                    linewidths=2,
                    label=f"True endpoints {i+1}" if i == 0 else "",
                )
                self.ax_3d.scatter(
                    [true_top[0]],
                    [true_top[1]],
                    [true_top[2]],
                    c=[color],
                    s=100,
                    marker="D",
                    edgecolors="black",
                    linewidths=2,
                )

            # Mark seed point (click location)
            if hasattr(rod, "click_point") and rod.click_point is not None:
                click = np.array(rod.click_point)
                self.ax_3d.scatter(
                    [click[0]],
                    [click[1]],
                    [click[2]],
                    c="red",
                    s=100,
                    marker="*",
                    edgecolors="white",
                    linewidths=2,
                    zorder=10,
                )
                # Add label
                self.ax_3d.text(
                    click[0],
                    click[1],
                    click[2] + 5,
                    "SEED",
                    fontsize=8,
                    color="red",
                    fontweight="bold",
                    ha="center",
                )

            # Add rod number
            self.ax_3d.text(
                center[0],
                center[1],
                center[2],
                f"{i+1}",
                fontsize=12,
                color=color,
                fontweight="bold",
                bbox={
                    "boxstyle": "circle,pad=0.3",
                    "facecolor": "white",
                    "edgecolor": color,
                    "alpha": 0.8,
                },
            )

        self._setup_3d_axes()

        if len(rods) <= 8:
            self.ax_3d.legend(loc="upper left", fontsize=8, framealpha=0.8)

    def plot_point_cloud(
        self, points: np.ndarray, title: str = "Extracted Point Cloud"
    ) -> None:
        """Plot a 3D point cloud."""
        if self.ax_3d is None:
            return

        self.ax_3d.clear()
        self.ax_3d.set_title(title)

        # Downsample if too many points
        if len(points) > 10000:
            indices = np.random.choice(len(points), 10000, replace=False)
            display_points = points[indices]
        else:
            display_points = points

        self.ax_3d.scatter(
            display_points[:, 0],
            display_points[:, 1],
            display_points[:, 2],
            c="gray",
            s=1,
            alpha=0.5,
        )

        self.ax_3d.text2D(
            0.05,
            0.95,
            f"{len(points)} voxels extracted",
            transform=self.ax_3d.transAxes,
            fontsize=10,
        )

        self._setup_3d_axes()

    def plot_registration_result(
        self, result: FrameRegistrationResult, reference_frame: Optional[list] = None
    ) -> None:
        """Plot registration result with transformed rods and reference frame."""
        if self.ax_3d is None:
            return

        self.ax_3d.clear()
        title = (
            f"Registered to Frame Space (RMSE: {result.rmse:.2f}mm)"
            if result.success
            else "Registration Failed"
        )
        self.ax_3d.set_title(title)

        # Plot only transformed rods (no original positions)
        if result.fiducial_rods:
            colors = plt.cm.rainbow(np.linspace(0, 1, len(result.fiducial_rods)))

            for i, rod in enumerate(result.fiducial_rods):
                color = colors[i]

                # Transform endpoints
                # Use visualization transform if available (handles negative determinant)
                transform = getattr(
                    result, "visualization_transform", result.transformation_matrix
                )
                bottom_h = np.append(rod.bottom_point, 1)
                top_h = np.append(rod.top_point, 1)
                bottom = (transform @ bottom_h)[:3]
                top = (transform @ top_h)[:3]

                # Transformed position only
                self.ax_3d.plot(
                    [bottom[0], top[0]],
                    [bottom[1], top[1]],
                    [bottom[2], top[2]],
                    color=color,
                    linewidth=3,
                    alpha=0.8,
                    label=f"Rod {i+1}",
                )

        # Plot reference frame if provided
        if reference_frame:
            for fid in reference_frame:
                self.ax_3d.plot(
                    [fid.start_point[0], fid.end_point[0]],
                    [fid.start_point[1], fid.end_point[1]],
                    [fid.start_point[2], fid.end_point[2]],
                    "b-",
                    linewidth=3,
                    alpha=0.5,
                )

                mid = (fid.start_point + fid.end_point) / 2
                self.ax_3d.text(
                    mid[0],
                    mid[1],
                    mid[2],
                    fid.name.replace("_", "\n"),
                    fontsize=7,
                    color="blue",
                    alpha=0.8,
                )

        # Add coordinate axes
        origin = np.array([100, 100, 100])
        for vec, color, _label in [
            ([30, 0, 0], "r", "X"),
            ([0, 30, 0], "g", "Y"),
            ([0, 0, 30], "b", "Z"),
        ]:
            self.ax_3d.quiver(
                origin[0],
                origin[1],
                origin[2],
                vec[0],
                vec[1],
                vec[2],
                color=color,
                arrow_length_ratio=0.1,
                alpha=0.7,
            )

        # Add transformation parameters box
        if result.transformation_matrix is not None:
            # Use visualization transform for display (handles negative determinant)
            display_transform = getattr(
                result, "visualization_transform", result.transformation_matrix
            )

            # Extract rotation and translation
            rotation_matrix = display_transform[:3, :3]
            translation = display_transform[:3, 3]

            # Calculate rotation angles (only if not a reflection)
            det = np.linalg.det(result.transformation_matrix[:3, :3])
            if det > 0:
                from scipy.spatial.transform import Rotation

                r = Rotation.from_matrix(rotation_matrix)
                angles = r.as_euler("xyz", degrees=True)
            else:
                # For reflections, we can't extract meaningful Euler angles
                angles = [0, 0, 0]  # Display zeros for reflection

            transform_text = "Transform Parameters:\n"
            transform_text += "Translation (mm):\n"
            transform_text += f"  X: {translation[0]:+.1f}\n"
            transform_text += f"  Y: {translation[1]:+.1f}\n"
            transform_text += f"  Z: {translation[2]:+.1f}\n"

            if det < 0:
                transform_text += "Type: Reflection\n"
                transform_text += "(Includes axis inversions)"
            else:
                transform_text += "Rotation (deg):\n"
                transform_text += f"  X: {angles[0]:+.1f}°\n"
                transform_text += f"  Y: {angles[1]:+.1f}°\n"
                transform_text += f"  Z: {angles[2]:+.1f}°"

            self.ax_3d.text2D(
                0.02,
                0.98,
                transform_text,
                transform=self.ax_3d.transAxes,
                fontsize=8,
                verticalalignment="top",
                bbox={"boxstyle": "round", "facecolor": "lightblue", "alpha": 0.9},
            )

        # Add registration statistics if available (lower right to avoid legend)
        if hasattr(result, "_registration") and hasattr(
            result._registration, "registration_errors"
        ):
            stats = result._registration.registration_errors
            stats_text = "Registration Quality:\n"
            stats_text += f"RMSE: {stats['rmse']:.2f}mm\n"
            stats_text += f"Mean: {stats['mean']:.2f}mm\n"
            stats_text += f"Std: {stats['std']:.2f}mm\n"
            stats_text += f"Max: {stats['max']:.2f}mm"

            self.ax_3d.text2D(
                0.98,
                0.02,
                stats_text,
                transform=self.ax_3d.transAxes,
                fontsize=8,
                verticalalignment="bottom",
                horizontalalignment="right",
                bbox={"boxstyle": "round", "facecolor": "wheat", "alpha": 0.9},
            )

        self._setup_3d_axes()
        self.ax_3d.legend(loc="upper right", fontsize=8, framealpha=0.8)

        # Force canvas update to show changes immediately
        if hasattr(self, "fig") and hasattr(self.fig, "canvas"):
            self.fig.canvas.draw_idle()
            self.fig.canvas.flush_events()

    def _setup_3d_axes(self) -> None:
        """Set up 3D axes properties."""
        if self.ax_3d is None:
            return

        self.ax_3d.set_xlabel("X (mm)")
        self.ax_3d.set_ylabel("Y (mm)")
        self.ax_3d.set_zlabel("Z (mm)")
        self.ax_3d.set_box_aspect([1, 1, 1])
        self.ax_3d.view_init(elev=20, azim=45)
        self.ax_3d.grid(True, alpha=0.3)

    def update_display(self) -> None:
        """Update the display."""
        if self.fig is not None:
            self.fig.canvas.draw_idle()
            self.fig.canvas.flush_events()
            plt.pause(0.001)

    def connect_callback(self, event: str, callback: Callable) -> None:
        """Connect a callback to a matplotlib event."""
        if self.fig is not None:
            cid = self.fig.canvas.mpl_connect(event, callback)
            self.callbacks[event] = cid

    def disconnect_callbacks(self) -> None:
        """Disconnect all callbacks."""
        if self.fig is not None:
            for cid in self.callbacks.values():
                self.fig.canvas.mpl_disconnect(cid)
            self.callbacks.clear()

    def show(self) -> None:
        """Show the figure."""
        plt.show()

    def close(self) -> None:
        """Close the figure."""
        if self.fig is not None:
            plt.close(self.fig)
