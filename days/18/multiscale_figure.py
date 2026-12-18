import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import scipy.sparse
from matplotlib import patheffects
from matplotlib.axes import Axes
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.contour import ContourSet
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.tri import Triangulation
from numpy.typing import NDArray

from advent.style.colormap import Colormap
from advent.style.figure_size import FigureSize
from advent.style.palette import Palette
from advent.style.style import Style
from multiscale_mesh import MultiscaleMesh
from snowflake_field import SnowflakeField


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class MultiscaleFigure:
    """
    The picture of the day: the coefficient, some basis functions, and the solution.

    Three panels in a row. The left one is the coefficient ``a`` with the coarse grid
    drawn over it. The middle one is the sum of the basis functions of a few coarse
    vertices that are at least two squares apart, so that their supports meet only
    along edges and the sum shows each function. They are the vertices with the most
    snowflakes around them, and the level lines of the sum are drawn with the outlines
    of the snowflakes, to show how the functions bend around them. The right one is
    the multiscale solution ``u_H`` in the warm map, with the outlines. Each panel has
    its own colour bar. The relative energy error of ``u_H`` against the fine solution
    is printed under the panels.
    """

    EDGE_PAD: ClassVar[float] = 0.25
    """
    The space to keep free at the edge of the figure, in inches.

    The preview of a ``FigureSize.WIDE`` figure crops 0.15 in at the top and at the
    bottom, so this is a little more, as on days 02 and 03.
    """

    BAR_STYLE: ClassVar[dict[str, float]] = {
        "fraction": 0.05,
        "pad": 0.02,
        "aspect": 25,
    }
    """The matplotlib keywords for the thickness, gap and length of a colour bar."""

    NODE_SPACING: ClassVar[int] = 2
    """
    The least distance, in coarse squares, between two vertices of the middle panel.

    A basis function lives within one square of its vertex, so vertices two squares
    apart have supports that share only an edge.
    """

    FUNCTION_COUNT: ClassVar[int] = 6
    """The most basis functions of the middle panel: a few, so that each can be seen."""

    LEVELS: ClassVar[tuple[float, ...]] = tuple(0.1 * k for k in range(1, 10))
    """The values of the sum of the basis functions that get a level line."""

    LINE_WIDTH: ClassVar[float] = 0.4
    """The width in points of every line drawn on a panel."""

    OUTLINE_WIDTH: ClassVar[float] = 1.1
    """
    The width in points of the dark stroke under every line.

    A gold line alone is readable on the dark background and not on the white
    snowflakes, where the dark stroke is: so each line carries both.
    """

    mesh: MultiscaleMesh
    """The meshes of the unit square."""

    field: SnowflakeField
    """The coefficient, for the outlines of the snowflakes."""

    coefficient: NDArray[np.float64]
    """The coefficient on each fine triangle."""

    basis: scipy.sparse.csr_matrix
    """The glued basis functions as columns."""

    solution: NDArray[np.float64]
    """The multiscale solution at the fine nodes."""

    error: float
    """The relative energy error of the multiscale solution."""

    def __post_init__(self) -> None:
        """
        Refuse an error that cannot be printed as a share.

        :raises ValueError: If ``error`` is not finite or is negative.
        """
        if not (math.isfinite(self.error) and self.error >= 0.0):
            raise ValueError(f"error must be finite and not negative, got {self.error}")

    @property
    def vertices(self) -> list[int]:
        """
        The coarse vertices of the middle panel, the ones with most snowflakes around.

        A vertex scores the snowflakes in the squares around it, 1 for each of the two
        squares that its star covers whole and one half for each of the two it covers
        half. Interior vertices are taken by score, then by number, as long as they are
        ``NODE_SPACING`` squares or more from the ones taken, at most
        ``FUNCTION_COUNT`` of them.
        """
        side = self.mesh.coarse_cells
        owned = np.zeros((side, side))
        for shape in self.field.inclusions:
            centre = shape.polygon.centroid
            owned[
                min(int(centre.y * side), side - 1), min(int(centre.x * side), side - 1)
            ] += 1.0

        scores = {
            (i, j): owned[j - 1, i - 1]
            + owned[j, i]
            + 0.5 * (owned[j, i - 1] + owned[j - 1, i])
            for j in range(1, side)
            for i in range(1, side)
        }
        chosen: list[tuple[int, int]] = []
        for (i, j), _ in sorted(scores.items(), key=lambda item: -item[1]):
            if len(chosen) == self.FUNCTION_COUNT:
                break
            if all(max(abs(i - a), abs(j - b)) >= self.NODE_SPACING for a, b in chosen):
                chosen.append((i, j))
        return [j * (side + 1) + i for i, j in chosen]

    def draw(self) -> Figure:
        """
        Draw the three panels.

        :returns: The figure.
        """
        points = self.mesh.coordinates
        fine = Triangulation(points[:, 0], points[:, 1], self.mesh.triangles)
        coarse_points = self.mesh.coarse_coordinates
        coarse = Triangulation(
            coarse_points[:, 0], coarse_points[:, 1], self.mesh.coarse_triangles
        )
        low, high = float(self.coefficient.min()), float(self.coefficient.max())
        summed = np.asarray(self.basis[:, self.vertices].sum(axis=1)).ravel()

        figure = Style.figure(FigureSize.WIDE)
        figure.set_layout_engine(
            "constrained", h_pad=self.EDGE_PAD, w_pad=self.EDGE_PAD
        )
        coefficient, functions, solution = figure.subplots(1, 3)

        stripes = coefficient.tripcolor(
            fine,
            facecolors=self.coefficient,
            cmap=ListedColormap([Palette.NIGHT_BLUE.value, Palette.SNOW_WHITE.value]),
            norm=Normalize(low, high),
            edgecolors="face",
            linewidth=0.2,
        )
        coefficient.set_title(r"coefficient $a$, coarse grid")
        self._stroke_lines(coefficient.triplot(coarse, linewidth=self.LINE_WIDTH))
        bar = figure.colorbar(
            stripes,
            ax=coefficient,
            location="bottom",
            ticks=[0.75 * low + 0.25 * high, 0.25 * low + 0.75 * high],
            **self.BAR_STYLE,
        )
        bar.set_ticklabels([f"{low:g}", f"{high:g}"])

        image = functions.tripcolor(
            fine,
            summed,
            cmap=Colormap.COLD.colormap,
            norm=Normalize(0.0, 1.0),
            shading="gouraud",
        )
        functions.set_title(r"basis functions $\varphi_i$")
        self._stroke_contours(
            functions.tricontour(
                fine,
                summed,
                levels=list(self.LEVELS),
                colors=Palette.SNOW_WHITE.value,
                linewidths=self.LINE_WIDTH,
            )
        )
        self._outline(functions)
        figure.colorbar(image, ax=functions, location="bottom", **self.BAR_STYLE)

        image = solution.tripcolor(
            fine,
            self.solution,
            cmap=Colormap.WARM.colormap,
            norm=Normalize(0.0, float(self.solution.max())),
            shading="gouraud",
        )
        solution.set_title(r"multiscale solution $u_H$")
        self._outline(solution)
        figure.colorbar(image, ax=solution, location="bottom", **self.BAR_STYLE)

        for axes in (coefficient, functions, solution):
            axes.set_xlim(0.0, 1.0)
            axes.set_ylim(0.0, 1.0)
            axes.set_aspect("equal")
            axes.set_axis_off()
        figure.supxlabel(r"$\|u_H - u_h\|_a\,/\,\|u_h\|_a = " rf"{self.error:.3f}$")
        return figure

    def _outline(self, axes: Axes) -> None:
        """
        Draw the outlines of the snowflakes on a panel.

        :param axes: The panel.
        """
        for shape in self.field.inclusions:
            x, y = shape.polygon.exterior.xy
            self._stroke_lines(axes.plot(x, y, linewidth=self.LINE_WIDTH))

    def _stroke_lines(self, lines: list[Line2D]) -> None:
        """
        Make each line gold with a dark stroke, so it reads on a dark and a light map.

        :param lines: The lines of a ``plot`` or ``triplot``.
        """
        for line in lines:
            line.set_color(Palette.GOLD.value)
            line.set_path_effects([self._stroke()])

    def _stroke_contours(self, contours: ContourSet) -> None:
        """
        Give level lines a dark stroke, so they read on both ends of a colour map.

        :param contours: The level lines of a ``tricontour``, drawn in white.
        """
        contours.set_path_effects([self._stroke()])

    def _stroke(self) -> patheffects.AbstractPathEffect:
        """Return the dark stroke that goes under every line."""
        return patheffects.withStroke(
            linewidth=self.OUTLINE_WIDTH, foreground=Palette.NIGHT_BLUE.value
        )
