from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from numpy.typing import NDArray

from advent.style.colormap import Colormap
from advent.style.figure_size import FigureSize
from advent.style.palette import Palette
from advent.style.style import Style
from light_string import LightString


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
# housestyle: ignore[dataclass-unvalidated] the arrays come from LightString
class LightFigure:
    """
    The two panels of day 13: the data on the left, the solution on the right.

    Both panels show the outline of the star and the lights around it. The left one
    draws the data along the outline in the cold map, and the right one the solution
    at the grid points inside the star in the warm map. Both colour bars run from -1 to
    1: the data is a cosine, and by the maximum principle the solution stays in its
    range up to the error of the fit.
    """

    EDGE_PAD: ClassVar[float] = 0.25
    """The space kept free at the edge of the figure, in inches, as on day 03."""

    VALUE_RANGE: ClassVar[float] = 1.0
    """The colour scale of both panels runs from minus this value to this value."""

    MARGIN: ClassVar[float] = 0.04
    """The space between the lights and the edge of a panel, in units of the star."""

    outline: NDArray[np.float64]
    """Points of the boundary in order, shape ``(P, 2)``; the outline closes up."""

    data: NDArray[np.float64]
    """The boundary data at the outline points, shape ``(P,)``."""

    lights: NDArray[np.float64]
    """The positions of the lights, shape ``(N, 2)``."""

    grid: LightString.Grid
    """The grid over the star."""

    solution: NDArray[np.float64]
    """The solution at the nodes of the grid that are inside, shape ``(K,)``."""

    def draw(self) -> Figure:
        """
        Draw the figure.

        :returns: The figure, ``FigureSize.WIDE`` with a colour bar for each panel.
        """
        norm = Normalize(vmin=-self.VALUE_RANGE, vmax=self.VALUE_RANGE)
        figure = Style.figure(FigureSize.WIDE)
        figure.set_layout_engine(
            "constrained", h_pad=self.EDGE_PAD, w_pad=self.EDGE_PAD
        )
        left, right = figure.subplots(1, 2)

        closed = np.vstack([self.outline, self.outline[:1]])
        segments = np.stack([closed[:-1], closed[1:]], axis=1)
        # A casing in the dark colour keeps the light end of the map readable on the
        # light background.
        left.add_collection(
            LineCollection(
                segments,
                colors=Palette.NIGHT_BLUE.value,
                linewidths=9.0,
                capstyle="round",
            )
        )
        ribbon = LineCollection(
            segments,
            array=self.data,
            cmap=Colormap.COLD.value,
            norm=norm,
            linewidths=6.5,
            capstyle="round",
        )
        left.add_collection(ribbon)
        left.set_title(r"boundary data $g$")
        figure.colorbar(
            ribbon, ax=left, shrink=0.7, ticks=[-1.0, 0.0, 1.0], format="%g"
        )

        step_x, step_y = (
            self.grid.x[1] - self.grid.x[0],
            self.grid.y[1] - self.grid.y[0],
        )
        # Zeros under the mask: ``masked_all`` leaves uninitialised memory there,
        # which the image resampling reads and may overflow on.
        values = np.ma.array(np.zeros(self.grid.inside.shape), mask=~self.grid.inside)
        values[self.grid.inside] = self.solution
        image = right.imshow(
            values,
            origin="lower",
            extent=(
                self.grid.x[0] - 0.5 * step_x,
                self.grid.x[-1] + 0.5 * step_x,
                self.grid.y[0] - 0.5 * step_y,
                self.grid.y[-1] + 0.5 * step_y,
            ),
            cmap=Colormap.WARM.value,
            norm=norm,
            interpolation="nearest",
        )
        # A light halo keeps the dark outline readable on the dark end of the map.
        right.plot(
            closed[:, 0], closed[:, 1], color=Palette.SNOW_WHITE.value, linewidth=4.0
        )
        right.plot(
            closed[:, 0], closed[:, 1], color=Palette.NIGHT_BLUE.value, linewidth=1.6
        )
        right.set_title(r"solution $u$")
        figure.colorbar(
            image, ax=right, shrink=0.7, ticks=[-1.0, 0.0, 1.0], format="%g"
        )

        for axes in (left, right):
            self._draw_lights(axes)
        return figure

    def _draw_lights(self, axes: Axes) -> None:
        """
        Draw the lights on a panel and frame it around them.

        :param axes: The panel.
        """
        axes.scatter(
            self.lights[:, 0],
            self.lights[:, 1],
            s=16.0,
            facecolors=Palette.GOLD.value,
            edgecolors=Palette.NIGHT_BLUE.value,
            linewidths=0.8,
            zorder=3,
        )
        low = self.lights.min(axis=0) - self.MARGIN
        high = self.lights.max(axis=0) + self.MARGIN
        axes.set_xlim(low[0], high[0])
        axes.set_ylim(low[1], high[1])
        axes.set_aspect("equal")
        axes.set_axis_off()
