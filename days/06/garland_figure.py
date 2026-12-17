from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import shapely
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.tri import Triangulation

from advent.shapes.shape import Shape
from advent.style.colormap import Colormap
from advent.style.figure_size import FigureSize
from advent.style.palette import Palette
from advent.style.style import Style
from garland_source import GarlandSource
from poisson_solution import PoissonSolution


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
# housestyle: ignore[dataclass-unvalidated] any solution, source and shape are legal
class GarlandFigure:
    """
    The figure of the day: the source, the adapted mesh and the solution, side by side.

    The mesh is drawn in gold on a green tree, so that the fine triangles along the
    garlands light up.
    """

    TOP: ClassVar[float] = 3.95
    """
    The height of the tree tops above the foot of the figure, in inches.

    It leaves room for the titles below the 0.15 in that the preview crops at the top.
    """

    MESH_HEIGHT: ClassVar[float] = 3.65
    """The height of the middle tree in inches, down to above the crop at the foot."""

    SIDE_HEIGHT: ClassVar[float] = 3.1
    """The height of the two outer trees in inches, with room for a colour bar below."""

    SIDE_OFFSET: ClassVar[float] = 2.6
    """The distance of the axis of an outer tree from the middle, in inches."""

    BAR: ClassVar[tuple[float, float, float]] = (0.58, 1.5, 0.09)
    """The foot, the width and the thickness of a colour bar, in inches."""

    MESH_LINE: ClassVar[float] = 0.35
    """The width of a mesh line in points, less than a pixel of the figure."""

    PIXELS: ClassVar[int] = 1200
    """The number of sample points of the source along the height of the tree."""

    solution: PoissonSolution
    """The solution on the adapted mesh."""

    source: GarlandSource
    """The heat source."""

    shape: Shape
    """The tree."""

    def draw(self) -> Figure:
        """
        Draw the figure.

        :returns: The figure.
        """
        figure = Style.figure(FigureSize.WIDE)
        figure.set_layout_engine("none")
        left = self._tree_axes(
            figure, offset=-self.SIDE_OFFSET, height=self.SIDE_HEIGHT
        )
        middle = self._tree_axes(figure, offset=0.0, height=self.MESH_HEIGHT)
        right = self._tree_axes(
            figure, offset=self.SIDE_OFFSET, height=self.SIDE_HEIGHT
        )
        outline = shapely.get_coordinates(self.shape.polygon.exterior)
        mesh = Triangulation(*self.solution.points, self.solution.triangles)

        # The source is sampled on pixels, not on the mesh, as it is what is given.
        min_x, min_y, max_x, max_y = self.shape.bounds
        x = np.linspace(min_x, max_x, round(self.PIXELS * (max_x - min_x)))
        y = np.linspace(min_y, max_y, self.PIXELS)
        grid = np.stack(np.meshgrid(x, y))
        glow = left.imshow(
            self.source(grid),
            origin="lower",
            extent=(min_x, max_x, min_y, max_y),
            cmap=Colormap.COLD.colormap,
            vmin=0.0,
            vmax=1.0,
            aspect="auto",
        )
        (tree,) = left.fill(*outline.T, facecolor="none", edgecolor="none")
        glow.set_clip_path(tree)
        left.set_title("source $f$")
        figure.colorbar(
            glow,
            cax=self._bar_axes(figure, offset=-self.SIDE_OFFSET),
            orientation="horizontal",
            ticks=[0.0, 1.0],
            format="%g",
        )

        middle.fill(*outline.T, color=Palette.FOREST_GREEN.value, linewidth=0.0)
        middle.triplot(mesh, color=Palette.GOLD.value, linewidth=self.MESH_LINE)
        middle.set_title("adapted mesh")

        heat = right.tripcolor(
            mesh,
            self.solution.values,
            shading="gouraud",
            cmap=Colormap.WARM.colormap,
        )
        right.set_title("solution $u$")
        peak = float(self.solution.values.max())
        bar = figure.colorbar(
            heat,
            cax=self._bar_axes(figure, offset=self.SIDE_OFFSET),
            orientation="horizontal",
            ticks=[0.0, peak],
        )
        bar.ax.set_xticklabels(["0", f"{peak:.4f}"])
        return figure

    def _tree_axes(self, figure: Figure, *, offset: float, height: float) -> Axes:
        """
        Add bare axes that just hold the tree.

        :param figure: The figure.
        :param offset: The distance of the axis of the tree from the middle, in inches.
        :param height: The height of the tree, in inches.
        :returns: The axes, with the top of the tree at ``TOP``.
        """
        min_x, min_y, max_x, max_y = self.shape.bounds
        width = height * (max_x - min_x) / (max_y - min_y)
        full_width, full_height = FigureSize.WIDE.value
        axes = figure.add_axes(
            (
                0.5 + (offset - 0.5 * width) / full_width,
                (self.TOP - height) / full_height,
                width / full_width,
                height / full_height,
            )
        )
        axes.set_xlim(min_x, max_x)
        axes.set_ylim(min_y, max_y)
        axes.set_axis_off()
        return axes

    def _bar_axes(self, figure: Figure, *, offset: float) -> Axes:
        """
        Add the axes of a colour bar below an outer tree.

        :param figure: The figure.
        :param offset: The distance of the bar from the middle, in inches.
        :returns: The axes.
        """
        foot, width, thickness = self.BAR
        full_width, full_height = FigureSize.WIDE.value
        return figure.add_axes(
            (
                0.5 + (offset - 0.5 * width) / full_width,
                foot / full_height,
                width / full_width,
                thickness / full_height,
            )
        )
