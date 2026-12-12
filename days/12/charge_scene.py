import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import pyvista
from numpy.typing import NDArray

from advent.solids.surface_mesh import SurfaceMesh
from advent.style.colormap import Colormap
from advent.style.scene_style import SceneStyle


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ChargeScene:
    """
    The tree, coloured by its surface charge density on a log scale.

    The charge density is one value per triangle and is drawn as it is, one colour per
    triangle. The colour range runs from the ``LOW_PERCENTILE`` to the
    ``HIGH_PERCENTILE`` of the positive values over the triangles, and values outside
    it take the colour of the end. The charge piles up on the rims, where the density
    has an integrable singularity that the grid resolves only as a few large values,
    so the range is cut there and not at the maximum. The true density is positive,
    but at the inner corners, where it tends to 0, the piecewise constant solution
    has some negative values, which a log scale cannot show. They are left out of the
    percentiles, so that the bottom of the range does not depend on how many there
    are, and they take the colour of the bottom end, as every value below it does.
    """

    LOW_PERCENTILE: ClassVar[float] = 2.0
    """The percentile of the positive density at the bottom of the colour range."""

    HIGH_PERCENTILE: ClassVar[float] = 98.0
    """The percentile of the positive density at the top of the colour range."""

    ELEVATION_DEGREES: ClassVar[float] = 8.0
    """
    The angle of the line of sight above the ground, in degrees.

    Low enough that the trunk shows under the overhang of the lowest cone.
    """

    AZIMUTH_DEGREES: ClassVar[float] = 30.0
    """The turn of the line of sight about the vertical axis, in degrees."""

    ZOOM: ClassVar[float] = 1.1
    """The factor by which the view is closer than the one that fits the whole scene."""

    surface: SurfaceMesh
    """The triangle mesh of the tree."""

    density: NDArray[np.float64]
    """The surface charge density, one value per triangle of ``surface``."""

    def __post_init__(self) -> None:
        """
        Refuse a density whose colour range a log scale cannot show.

        :raises ValueError: If ``density`` does not have one value per triangle, a
            value is not finite, no value is positive, or the colour range is not
            positive and increasing.
        """
        if self.density.shape != (self.surface.triangles.shape[0],):
            raise ValueError(
                f"density must have one value per triangle, shape "
                f"({self.surface.triangles.shape[0]},), got {self.density.shape}"
            )
        if not np.all(np.isfinite(self.density)):
            raise ValueError("the density must be finite")
        if not np.any(self.density > 0.0):
            raise ValueError("the density has no positive value, a log scale needs one")
        low, high = self.colour_range
        # Written as a negation, so that a NaN bound fails too.
        if not 0.0 < low < high:
            raise ValueError(
                "the colour range of a log scale must be positive and increasing, "
                f"the percentiles of the positive density give {low:.3e} to {high:.3e}"
            )

    @property
    def colour_range(self) -> tuple[float, float]:
        """The positive density at the two percentiles that bound the colour scale."""
        low, high = np.percentile(
            self.density[self.density > 0.0],
            [self.LOW_PERCENTILE, self.HIGH_PERCENTILE],
        )
        return float(low), float(high)

    def plotter(self) -> pyvista.Plotter:
        """
        Build the scene in an off-screen plotter with the window size of ``SceneStyle``.

        :returns: The plotter, its camera set to the starting view; the caller exports
            the scene and closes it.
        """
        mesh = pyvista.PolyData.from_regular_faces(
            self.surface.points.T, self.surface.triangles
        )
        low, high = self.colour_range
        mesh.cell_data["sigma"] = np.clip(self.density, low, high)

        plotter = pyvista.Plotter(theme=SceneStyle.theme(), off_screen=True)
        plotter.add_mesh(
            mesh,
            scalars="sigma",
            cmap=Colormap.WARM.value,
            log_scale=True,
            clim=(low, high),
            smooth_shading=False,
            scalar_bar_args={
                "title": "charge density",
                "vertical": True,
                "fmt": "%.2g",
                "n_labels": 4,
                "title_font_size": 24,
                "label_font_size": 18,
                "position_x": 0.88,
                "position_y": 0.1,
                "height": 0.5,
                "width": 0.05,
            },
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
