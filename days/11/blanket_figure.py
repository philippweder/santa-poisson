from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from matplotlib import patheffects
from matplotlib.figure import Figure
from matplotlib.tri import Triangulation
from numpy.typing import NDArray

from advent.style.colormap import Colormap
from advent.style.figure_size import FigureSize
from advent.style.palette import Palette
from advent.style.style import Style


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
# housestyle: ignore[dataclass-unvalidated] the arrays come from one mesh and its solve
class BlanketFigure:
    """
    The picture of the day: the obstacle on the left and the blanket on the right.

    The left panel uses the cold map, the right one the warm map and outlines the
    contact set. Each panel has its own colour bar. Both are drawn on the triangles of
    the mesh, with the nodal values interpolated.
    """

    EDGE_PAD: ClassVar[float] = 0.25
    """
    The space to keep free at the edge of the figure, in inches.

    The preview of a ``FigureSize.WIDE`` figure crops 0.15 in at the top and at the
    bottom, so this is a little more, as on days 02 and 03.
    """

    OUTLINE_LEVEL: ClassVar[float] = 0.5
    """
    The level at which the indicator of the contact nodes is contoured.

    Level 1/2 cuts every edge between a contact and a non-contact node at its midpoint,
    so the outline shows round a single node; near 1 it would shrink to a point.
    """

    points: NDArray[np.float64]
    """The node coordinates, shape ``(2, n)``."""

    triangles: NDArray[np.int32]
    """The node indices of each triangle, shape ``(m, 3)``."""

    obstacle: NDArray[np.float64]
    """The nodal values of the obstacle ``ψ``."""

    blanket: NDArray[np.float64]
    """The nodal values of the blanket ``u``."""

    contact: NDArray[np.bool_]
    """Whether each node is in the contact set."""

    def draw(self) -> Figure:
        """
        Draw the two panels.

        :returns: The figure.
        """
        triangulation = Triangulation(self.points[0], self.points[1], self.triangles)

        figure = Style.figure(FigureSize.WIDE)
        figure.set_layout_engine(
            "constrained", h_pad=self.EDGE_PAD, w_pad=self.EDGE_PAD
        )
        left, right = figure.subplots(1, 2)

        obstacle_image = left.tripcolor(
            triangulation,
            self.obstacle,
            shading="gouraud",
            cmap=Colormap.COLD.colormap,
            vmin=0.0,
            vmax=float(self.obstacle.max()),
        )
        left.set_title(r"obstacle $\psi$")
        figure.colorbar(obstacle_image, ax=left, shrink=0.7)

        blanket_image = right.tripcolor(
            triangulation,
            self.blanket,
            shading="gouraud",
            cmap=Colormap.WARM.colormap,
            vmin=0.0,
            vmax=float(self.blanket.max()),
        )
        outline = right.tricontour(
            triangulation,
            self.contact.astype(np.float64),
            levels=[self.OUTLINE_LEVEL],
            colors=Palette.FOREST_GREEN.value,
            linewidths=1.2,
        )
        # Green vanishes on the dark end of the warm map; a light halo keeps it clear.
        outline.set_path_effects(
            [patheffects.withStroke(linewidth=2.8, foreground=Palette.SNOW_WHITE.value)]
        )
        right.set_title(r"blanket $u$, contact set outlined")
        figure.colorbar(blanket_image, ax=right, shrink=0.7)

        for axes in (left, right):
            axes.set_aspect("equal")
            # The left and bottom spines stay, with no ticks: the rim is near white.
            axes.set_xticks([])
            axes.set_yticks([])
        return figure
