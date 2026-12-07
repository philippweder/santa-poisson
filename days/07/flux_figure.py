import math
from dataclasses import dataclass
from typing import ClassVar

import dolfinx.mesh
import matplotlib.axes
import matplotlib.patheffects
import matplotlib.tri
import numpy as np
from matplotlib.figure import Figure
from numpy.typing import NDArray

from advent.shapes.shape import Shape
from advent.style.colormap import Colormap
from advent.style.palette import Palette
from advent.style.style import Style
from flux_solution import FluxSolution


@dataclass(frozen=True, slots=True, kw_only=True)
class FluxFigure:
    """
    The picture of a candle solution: temperature as colour, flux as arrows.

    The temperature ``u`` is one colour per cell on ``Colormap.WARM``, hottest at the
    flame. The outline of the candle and of its flame lie over it. The flux ``sigma``
    is drawn at the midpoint of a thinned set of cells, one arrow each, pointing the
    way the heat flows, which is away from the flame. Outlines and arrows are drawn
    in ``Palette.NIGHT_BLUE`` with a ``Palette.SNOW_WHITE`` halo, since neither colour
    alone is readable on both ends of the colour map.
    """

    ARROW_LENGTH_FACTOR: ClassVar[float] = 1.3
    """
    The length of the longest arrow, in arrow spacings.

    A heuristic: a little over one spacing, so that the arrows read as flow lines.
    """

    ARROW_SHAFT_WIDTH: ClassVar[float] = 0.0028
    """The width of an arrow shaft, as a fraction of the width of the axes."""

    ARROW_HEAD: ClassVar[tuple[float, float, float]] = (3.5, 4.5, 4.0)
    """The head width, head length and head axis length, in shaft widths."""

    ARROW_EDGE_WIDTH: ClassVar[float] = 0.6
    """The width in points of the light edge of an arrow."""

    HALO_WIDTH: ClassVar[float] = 3.0
    """The width in points of the light halo of an outline."""

    LINE_WIDTH: ClassVar[float] = 1.5
    """The width in points of an outline."""

    LENGTH_EXPONENT: ClassVar[float] = 0.25
    """
    The arrow length grows as the flux magnitude to this power.

    The flux falls off steeply with the distance from the flame, so a linear length
    leaves the far arrows too short to read. Only the length is compressed: a heuristic.
    """

    solution: FluxSolution
    """The solution to draw."""

    arrow_spacing: float
    """The distance between neighbouring arrows, in the units of the candle."""

    def __post_init__(self) -> None:
        """
        Refuse an arrow spacing that is not a length.

        :raises ValueError: If ``arrow_spacing`` is not finite and positive.
        """
        if not (math.isfinite(self.arrow_spacing) and self.arrow_spacing > 0.0):
            raise ValueError(
                f"arrow_spacing must be finite and positive, got {self.arrow_spacing}"
            )

    def draw(self) -> Figure:
        """
        Draw the temperature, the outlines and the flux arrows.

        :returns: A new figure in the calendar style.
        """
        Style.use()
        figure = Style.figure()
        axes = figure.subplots()

        domain = self.solution.domain
        mesh = domain.mesh
        triangulation = matplotlib.tri.Triangulation(
            mesh.geometry.x[:, 0], mesh.geometry.x[:, 1], mesh.geometry.dofmap
        )
        cell_temperature = self.solution.u.x.array[
            self.solution.u.function_space.dofmap.list[:, 0]
        ]
        image = axes.tripcolor(
            triangulation,
            facecolors=cell_temperature,
            cmap=Colormap.WARM.value,
            rasterized=True,
        )
        figure.colorbar(image, ax=axes, label="temperature $u$", shrink=0.8, pad=0.02)

        self._arrows(axes)
        for shape in (domain.candle, domain.flame):
            self._outline(axes, shape)

        axes.margins(0.0)
        axes.set_aspect("equal")
        axes.set_xlabel("x")
        axes.set_ylabel("y")
        return figure

    def _arrows(self, axes: matplotlib.axes.Axes) -> None:
        """
        Draw one arrow of the flux at each cell midpoint of a thinned set.

        :param axes: The axes to draw on.
        """
        mesh = self.solution.domain.mesh
        cells = np.arange(mesh.topology.index_map(mesh.topology.dim).size_local)
        midpoints = dolfinx.mesh.compute_midpoints(mesh, mesh.topology.dim, cells)
        chosen = self._thin(midpoints[:, :2])
        flux = self.solution.sigma.eval(midpoints[chosen], cells[chosen])
        magnitude = np.linalg.norm(flux, axis=1)
        scale = (
            self.ARROW_LENGTH_FACTOR
            * self.arrow_spacing
            * (magnitude / magnitude.max()) ** self.LENGTH_EXPONENT
        )
        direction = flux / magnitude[:, None]
        arrows = direction * scale[:, None]
        axes.quiver(
            midpoints[chosen, 0],
            midpoints[chosen, 1],
            arrows[:, 0],
            arrows[:, 1],
            angles="xy",
            scale_units="xy",
            scale=1.0,
            pivot="mid",
            color=Palette.NIGHT_BLUE.value,
            edgecolor=Palette.SNOW_WHITE.value,
            linewidth=self.ARROW_EDGE_WIDTH,
            width=self.ARROW_SHAFT_WIDTH,
            headwidth=self.ARROW_HEAD[0],
            headlength=self.ARROW_HEAD[1],
            headaxislength=self.ARROW_HEAD[2],
        )

    def _thin(self, points: NDArray[np.float64]) -> NDArray[np.intp]:
        """
        Pick one midpoint in each square of a lattice, the one nearest the centre.

        The lattice starts at the lower-left corner of the midpoints' bounding box,
        so that the first row and column of squares are not cut by the edge of the
        domain; the last ones may be.

        :param points: The midpoints, shape ``(n, 2)``.
        :returns: The indices of the picked midpoints, one per square that holds one.
        """
        spacing = self.arrow_spacing
        origin = points.min(axis=0)
        squares = np.floor((points - origin) / spacing).astype(np.int64)
        centres = origin + (squares + 0.5) * spacing
        distance = np.linalg.norm(points - centres, axis=1)
        order = np.lexsort((distance, squares[:, 1], squares[:, 0]))
        _, first = np.unique(squares[order], axis=0, return_index=True)
        return order[first]

    def _outline(self, axes: matplotlib.axes.Axes, shape: Shape) -> None:
        """
        Draw the outer boundary of a region, a dark line with a light halo.

        :param axes: The axes to draw on.
        :param shape: The region.
        """
        x, y = shape.polygon.exterior.xy
        axes.plot(
            x,
            y,
            color=Palette.NIGHT_BLUE.value,
            linewidth=self.LINE_WIDTH,
            path_effects=[
                matplotlib.patheffects.withStroke(
                    linewidth=self.HALO_WIDTH, foreground=Palette.SNOW_WHITE.value
                )
            ],
        )
