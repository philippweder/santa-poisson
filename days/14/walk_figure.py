from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar

import jax
import jax.numpy as jnp
import numpy as np
import shapely
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from numpy.typing import NDArray

from advent.shapes.shape import Shape
from advent.style.colormap import Colormap
from advent.style.figure_size import FigureSize
from advent.style.palette import Palette
from advent.style.style import Style
from boundary_data import BoundaryData

jax.config.update("jax_enable_x64", True)


@dataclass(frozen=True, slots=True, kw_only=True)
# housestyle: ignore[dataclass-unvalidated] the caller builds each field from its data
class WalkFigure:
    """
    The two panels of day 14: the boundary data with some walks, and the estimate.

    The left panel draws the data ``g`` along the outlines of the letters. The warm map
    runs from the darkest to the lightest colour of the calendar, so no single colour
    is readable all along it, and the letters stand on the lightest one. An outline is
    therefore a line coloured by ``g`` on a dark casing: wherever ``g`` is light the
    casing frames it, and wherever ``g`` is dark the casing is the line. The walks are
    thin lines in a green that reads on the light background.

    The right panel is the estimate on a grid, with a thin dark outline of the letters.
    Both panels use the warm map over 0 to 1, the range of the data.
    """

    EDGE_PAD: ClassVar[float] = 0.25
    """
    The space to keep free at the edge of the figure, in inches.

    The preview of a ``FigureSize.WIDE`` figure crops 0.15 in at the top and at the
    bottom, so this is a little more, as on day 03.
    """

    SEGMENT_LENGTH: ClassVar[float] = 0.004
    """The longest piece of an outline that gets one colour, in lengths of the word."""

    CASING_WIDTH: ClassVar[float] = 4.4
    """The width of the dark casing of the data, in points."""

    DATA_WIDTH: ClassVar[float] = 2.6
    """The width of the line coloured by the data, in points."""

    OUTLINE_WIDTH: ClassVar[float] = 0.8
    """The width of the outline in the right panel, in points."""

    WALK_WIDTH: ClassVar[float] = 1.4
    """The width of a walk, in points."""

    MARGIN: ClassVar[float] = 0.02
    """The space round the word in its axes, in heights of the word."""

    BAR_ROOM: ClassVar[float] = 0.2
    """The space under the word kept for the colour bar, in lengths of the word."""

    BAR_BOX: ClassVar[tuple[float, float, float, float]] = (0.2, 0.02, 0.6, 0.07)
    """The colour bar as ``(left, bottom, width, height)`` in the axes of its panel."""

    letters: Sequence[Shape]
    """The four letters."""

    data: BoundaryData
    """The boundary data, shown on the outlines."""

    estimate: NDArray[np.float64]
    """The estimate on the grid, shape ``(ny, nx)``, NaN outside the letters."""

    extent: tuple[float, float, float, float]
    """The extent ``(left, right, bottom, top)`` of the grid, for ``imshow``."""

    walks: Sequence[NDArray[np.float64]]
    """The walks to draw, each of shape ``(m, 2)``, all from one starting point."""

    def figure(self) -> Figure:
        """
        Draw the two panels, each with its own colour bar.

        :returns: The figure, of ``FigureSize.WIDE``.
        """
        figure = Style.figure(FigureSize.WIDE)
        figure.set_layout_engine(
            "constrained", h_pad=self.EDGE_PAD, w_pad=self.EDGE_PAD
        )
        left, right = figure.subplots(1, 2)
        norm = Normalize(0.0, 1.0)
        colormap = Colormap.WARM.colormap
        segments = self._segments()

        casing = LineCollection(
            segments,
            colors=Palette.NIGHT_BLUE,
            linewidths=self.CASING_WIDTH,
            capstyle="round",
            zorder=1,
        )
        coloured = LineCollection(
            segments,
            array=np.asarray(self.data.values(jnp.asarray(segments.mean(axis=1)))),
            cmap=colormap,
            norm=norm,
            linewidths=self.DATA_WIDTH,
            capstyle="round",
            zorder=2,
        )
        left.add_collection(casing)
        left.add_collection(coloured)
        for walk in self.walks:
            left.plot(
                walk[:, 0],
                walk[:, 1],
                color=Palette.FOREST_GREEN,
                linewidth=self.WALK_WIDTH,
                zorder=3,
            )
        start = self.walks[0][0]
        left.plot(
            [start[0]],
            [start[1]],
            "o",
            color=Palette.DEEP_RED,
            markersize=4.0,
            zorder=4,
        )
        left.set_title(f"boundary data $g$, {len(self.walks)} walks from a point")
        self._colour_bar(figure, left, coloured)

        image = right.imshow(
            np.ma.masked_invalid(self.estimate),
            origin="lower",
            extent=self.extent,
            cmap=colormap,
            norm=norm,
            interpolation="nearest",
        )
        right.add_collection(
            LineCollection(
                segments,
                colors=Palette.NIGHT_BLUE,
                linewidths=self.OUTLINE_WIDTH,
                capstyle="round",
                zorder=2,
            )
        )
        right.set_title(r"estimate of $u$ by walk on spheres")
        self._colour_bar(figure, right, image)
        for axes in (left, right):
            self._frame(axes)
        return figure

    def _segments(self) -> NDArray[np.float64]:
        """
        Return the outlines of the letters as short segments.

        :returns: The segments, shape ``(S, 2, 2)``, each of length at most
            ``SEGMENT_LENGTH``.
        """
        pieces: list[NDArray[np.float64]] = []
        for letter in self.letters:
            polygon = shapely.segmentize(letter.polygon, self.SEGMENT_LENGTH)
            for ring in (polygon.exterior, *polygon.interiors):
                corners = shapely.get_coordinates(ring)
                pieces.append(np.stack([corners[:-1], corners[1:]], axis=1))
        return np.concatenate(pieces)

    def _frame(self, axes: Axes) -> None:
        """
        Give a panel equal scales, room under the word for its colour bar, and no frame.

        :param axes: The panel.
        """
        left, right, bottom, top = self.extent
        margin = self.MARGIN * (top - bottom)
        axes.set_xlim(left - margin, right + margin)
        axes.set_ylim(bottom - margin - self.BAR_ROOM, top + margin)
        axes.set_aspect("equal")
        axes.set_axis_off()

    def _colour_bar(self, figure: Figure, axes: Axes, mappable: ScalarMappable) -> None:
        """
        Add a horizontal colour bar in the room under the word of a panel.

        A bar made beside the panel by the layout would sit at the foot of the picture,
        far from a word that is wider than it is high.

        :param figure: The figure of the panel.
        :param axes: The panel.
        :param mappable: The image or collection that the bar explains.
        """
        figure.colorbar(
            mappable,
            cax=axes.inset_axes(self.BAR_BOX),
            orientation="horizontal",
            ticks=[0.0, 1.0],
            format="%g",
        )
