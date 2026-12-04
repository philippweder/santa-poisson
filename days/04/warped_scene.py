import math
from dataclasses import dataclass
from typing import ClassVar

import dolfinx.fem
import dolfinx.plot
import numpy as np
import pyvista
from numpy.typing import NDArray

from advent.style.palette import Palette
from advent.style.scene_style import SceneStyle


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class WarpedScene:
    """
    The solution as a surface over the snowman, with a marker at each button.

    The surface is the graph of the solution, stretched along the vertical axis so that
    its highest point stands ``PEAK_HEIGHT`` of the height of the snowman above the
    plane. The stretch is the same for every point, so the shape is that of the
    solution, and the colour bar gives its values.
    """

    PEAK_HEIGHT: ClassVar[float] = 0.3
    """The height of the highest point over the plane, in heights of the snowman."""

    MARKER_RADIUS: ClassVar[float] = 0.02
    """The radius of a button marker, in heights of the snowman."""

    ELEVATION_DEGREES: ClassVar[float] = 38.0
    """The angle of the line of sight above the plane of the snowman, in degrees."""

    AZIMUTH_DEGREES: ClassVar[float] = 30.0
    """The turn of the line of sight about the vertical axis, in degrees."""

    ZOOM: ClassVar[float] = 1.2
    """The factor by which the view is closer than the one that fits the whole scene."""

    function: dolfinx.fem.Function
    """The P1 solution on the mesh of the snowman."""

    buttons: NDArray[np.float64]
    """The button centres, shape ``(3, 2)``, in the coordinates of the mesh."""

    def __post_init__(self) -> None:
        """
        Refuse a solution whose surface cannot be stretched.

        :raises ValueError: If the solution has no finite positive maximum, so that
            the stretch that sets the height of the surface is not defined.
        """
        peak = float(self.function.x.array.max())
        # Written as a negation, so that a NaN maximum is refused too.
        if not (math.isfinite(peak) and peak > 0.0):
            raise ValueError(
                f"the solution needs a finite positive maximum, got {peak}"
            )

    def plotter(self) -> pyvista.Plotter:
        """
        Build the scene in an off-screen plotter with the window size of ``SceneStyle``.

        :returns: The plotter, its camera set to the starting view; the caller exports
            the scene and closes it.
        """
        grid = pyvista.UnstructuredGrid(
            *dolfinx.plot.vtk_mesh(self.function.function_space)
        )
        grid.point_data["u"] = self.function.x.array
        _, _, min_y, max_y, _, _ = grid.bounds
        extent = max_y - min_y
        stretch = self.PEAK_HEIGHT * extent / float(self.function.x.array.max())
        surface = grid.warp_by_scalar("u", factor=stretch)

        # The surface is linear on each triangle, so sampling the flat grid at a
        # button gives the value of the solution there.
        centres = pyvista.PolyData(
            np.column_stack([self.buttons, np.zeros(len(self.buttons))])
        )
        heights = stretch * centres.sample(grid)["u"]

        plotter = pyvista.Plotter(theme=SceneStyle.theme(), off_screen=True)
        plotter.add_mesh(
            surface,
            scalars="u",
            smooth_shading=True,
            scalar_bar_args={
                "title": "u",
                "vertical": True,
                "fmt": "%.1e",
                "n_labels": 3,
                "title_font_size": 24,
                "label_font_size": 18,
                "position_x": 0.88,
                "position_y": 0.1,
                "height": 0.5,
                "width": 0.05,
            },
        )
        for (x, y), z in zip(self.buttons, heights, strict=True):
            marker = pyvista.Sphere(
                radius=self.MARKER_RADIUS * extent,
                center=(float(x), float(y), float(z)),
            )
            plotter.add_mesh(
                marker, color=Palette.FOREST_GREEN.value, smooth_shading=True
            )
        elevation = math.radians(self.ELEVATION_DEGREES)
        azimuth = math.radians(self.AZIMUTH_DEGREES)
        plotter.view_vector(
            (
                math.cos(elevation) * math.sin(azimuth),
                -math.cos(elevation) * math.cos(azimuth),
                math.sin(elevation),
            ),
            viewup=(0.0, 0.0, 1.0),
        )
        plotter.camera.zoom(self.ZOOM)
        return plotter
