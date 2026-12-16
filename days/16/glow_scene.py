import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import pyvista
from matplotlib.colors import ListedColormap
from numpy.typing import NDArray

from advent.solids.surface_mesh import SurfaceMesh
from advent.style.colormap import Colormap
from advent.style.palette import Palette
from advent.style.scene_style import SceneStyle
from lights import Lights
from potential_grid import PotentialGrid


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class GlowScene:
    """
    The tree, its lights and the nested isosurfaces of their potential.

    The surfaces are the level sets ``φ = c_k`` of the potential on the grid, found by
    marching cubes on the grid values (the ``contour`` of pyvista), at ``levels`` values
    ``c_k`` spaced geometrically from ``HIGH_MULTIPLE`` to ``LOW_MULTIPLE`` times the
    ``reference``, the mean of the potential over the surface of the tree. They are
    translucent and nested, and are coloured by their level in ``Colormap.WARM``, from
    ``COLOUR_LOW`` to ``COLOUR_HIGH`` of the map, so that the light end of the map does
    not vanish against the pale background. The tree is drawn dark, in the colour of
    the night. A subset of the lights, all the bright ones included, is drawn as
    points: the input of the day, in the same scene.

    The reference is the potential on the tree and not the largest value on the grid,
    which is the potential at the node nearest to a light and so moves with the lights
    drawn. Whether the surfaces are far enough apart for the grid to show them as
    separate is not assumed here: ``GapCheck`` measures it on the surfaces that
    ``surfaces`` returns.
    """

    HIGH_MULTIPLE: ClassVar[float] = 1.1
    """
    The level of the innermost surface, as a multiple of the ``reference``.

    A choice for the picture: a little above the mean on the tree, so that this surface
    encloses only the parts of the tree with the highest potential.
    """

    LOW_MULTIPLE: ClassVar[float] = 0.7
    """
    The level of the outermost surface, as a multiple of the ``reference``.

    A choice for the picture, meant to lie above the face values of the cube so that the
    outer surface closes. Nothing checks that; it holds from ``Parameters.MIN_LIGHTS``.
    """

    MIN_LEVELS: ClassVar[int] = 2
    """The fewest levels, which the geometric spacing between two multiples needs."""

    MAX_LEVELS: ClassVar[int] = 10
    """
    The most levels, a heuristic.

    Translucent shells hide one another, and the run time and the size of the scene
    grow with the number of surfaces.
    """

    SHOWN_LIGHTS: ClassVar[int] = 4000
    """The number of lights drawn, the bright ones included."""

    SURFACE_OPACITY: ClassVar[float] = 0.22
    """The opacity of an isosurface; a choice for the picture."""

    COLOUR_LOW: ClassVar[float] = 0.28
    """The position in ``Colormap.WARM`` of the outermost surface, its deep red."""

    COLOUR_HIGH: ClassVar[float] = 0.72
    """The position in ``Colormap.WARM`` of the innermost surface, near its gold."""

    ELEVATION_DEGREES: ClassVar[float] = 12.0
    """The angle of the line of sight above the ground, in degrees."""

    AZIMUTH_DEGREES: ClassVar[float] = 30.0
    """The turn of the line of sight about the vertical axis, in degrees."""

    ZOOM: ClassVar[float] = 1.2
    """The factor by which the view is closer than the one that fits the whole scene."""

    surface: SurfaceMesh
    """The triangle mesh of the tree."""

    grid: PotentialGrid
    """The grid of the potential."""

    values: NDArray[np.float64]
    """The potential at the grid points, in the order of ``PotentialGrid.nodes``."""

    lights: Lights
    """The lights, of which a subset is drawn."""

    reference: float
    """The mean of the potential over the surface of the tree; the levels scale it."""

    levels: int
    """The number of isosurfaces."""

    seed: int
    """The seed of the random choice of the lights that are drawn."""

    def __post_init__(self) -> None:
        """
        Refuse values that cannot give the surfaces, and a number of levels.

        :raises ValueError: If ``values`` does not have one number per grid point, a
            value is not finite, ``reference`` is not finite and positive, or
            ``levels`` is not an integer from ``MIN_LEVELS`` to ``MAX_LEVELS``.
        """
        count = self.grid.points_per_axis**3
        if self.values.shape != (count,):
            raise ValueError(
                f"values must have one value per grid point, shape ({count},), got "
                f"{self.values.shape}"
            )
        if not np.all(np.isfinite(self.values)):
            raise ValueError("the potential on the grid must be finite")
        # Written as a negation, so that a NaN reference is refused too.
        if not (math.isfinite(self.reference) and self.reference > 0.0):
            raise ValueError(
                f"reference must be finite and positive, got {self.reference}"
            )
        if (
            type(self.levels) is not int
            or not self.MIN_LEVELS <= self.levels <= self.MAX_LEVELS
        ):
            raise ValueError(
                f"levels must be an integer from {self.MIN_LEVELS} to "
                f"{self.MAX_LEVELS}, got {self.levels}"
            )

    @classmethod
    def multiples(cls, levels: int) -> NDArray[np.float64]:
        """
        Return the isosurface values as multiples of the ``reference``.

        :param levels: The number of ``levels``, at least ``MIN_LEVELS``.
        :returns: ``levels`` multiples from ``HIGH_MULTIPLE`` down to ``LOW_MULTIPLE``,
            spaced geometrically.
        """
        return np.geomspace(cls.HIGH_MULTIPLE, cls.LOW_MULTIPLE, levels)

    @property
    def level_values(self) -> NDArray[np.float64]:
        """The potential ``c_k`` of each isosurface, from the highest to the lowest."""
        return self.multiples(self.levels) * self.reference

    def surfaces(self) -> list[pyvista.PolyData]:
        """
        Find the isosurface of each level, on the grid, from the highest level down.

        :returns: One triangle mesh per level, each with the level as its
            ``potential`` array.
        :raises RuntimeError: If an isosurface is empty, which would make the number of
            surfaces shipped other than the number asked for.
        """
        spacing = self.grid.spacing
        image = pyvista.ImageData(
            dimensions=(self.grid.points_per_axis,) * 3,
            spacing=(spacing,) * 3,
            origin=self.grid.origin,
        )
        image.point_data["potential"] = self.values
        surfaces = []
        for level in self.level_values:
            surface = image.contour(isosurfaces=[float(level)], scalars="potential")
            if surface.n_points == 0:
                raise RuntimeError(
                    f"the isosurface at the potential {level:.4f} is empty, so the "
                    "scene would not show the number of surfaces asked for"
                )
            surfaces.append(surface)
        return surfaces

    def plotter(self, surfaces: list[pyvista.PolyData]) -> pyvista.Plotter:
        """
        Build the scene in an off-screen plotter with the window size of ``SceneStyle``.

        :param surfaces: The isosurfaces, as ``surfaces`` returns them.
        :returns: The plotter, its camera set to the starting view; the caller exports
            the scene and closes it.
        """
        contour = surfaces[0].append_polydata(*surfaces[1:])
        levels = self.level_values
        low, high = float(levels[-1]), float(levels[0])
        colours = ListedColormap(
            Colormap.WARM.colormap(np.linspace(self.COLOUR_LOW, self.COLOUR_HIGH, 256))
        )
        plotter = pyvista.Plotter(theme=SceneStyle.theme(), off_screen=True)
        plotter.add_mesh(
            pyvista.PolyData.from_regular_faces(
                self.surface.points.T, self.surface.triangles
            ),
            color=Palette.NIGHT_BLUE.value,
        )
        plotter.add_mesh(
            contour,
            scalars="potential",
            cmap=colours,
            clim=(low, high),
            opacity=self.SURFACE_OPACITY,
            smooth_shading=True,
            scalar_bar_args={
                "title": "potential",
                "vertical": True,
                "fmt": "%.2f",
                "n_labels": 4,
                "title_font_size": 24,
                "label_font_size": 18,
                "position_x": 0.88,
                "position_y": 0.1,
                "height": 0.5,
                "width": 0.05,
            },
        )

        rng = np.random.default_rng(self.seed)
        ordinary = np.flatnonzero(~self.lights.bright)
        shown = np.concatenate(
            [
                np.flatnonzero(self.lights.bright),
                rng.choice(
                    ordinary,
                    size=min(
                        ordinary.size, self.SHOWN_LIGHTS - int(self.lights.bright.sum())
                    ),
                    replace=False,
                ),
            ]
        )
        plotter.add_points(
            self.lights.points.T[shown],
            color=Palette.GOLD.value,
            point_size=4.0,
            render_points_as_spheres=True,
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
