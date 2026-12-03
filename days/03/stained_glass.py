from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import PolyCollection
from matplotlib.colors import Colormap, Normalize
from numpy.typing import NDArray

from advent.style.palette import Palette
from panes import Panes


@dataclass(frozen=True, slots=True, kw_only=True)
# housestyle: ignore[dataclass-unvalidated] any Panes is legal, and it validates itself
class StainedGlass:
    """
    Paints the panes of a window as stained glass: glass, then lead lines.

    No single colour is readable on a whole colour map, since the lightness of a map
    runs from the darkest to the lightest colour of the calendar, so any one colour
    meets panes of about its own lightness. A lead line is therefore a dark core on a
    light halo: wherever the glass is dark the halo shows, wherever it is light the
    core.
    """

    CORE_COLOUR: ClassVar[str] = Palette.NIGHT_BLUE
    """The colour of the core of a lead line, the darkest colour of the calendar."""

    HALO_COLOUR: ClassVar[str] = Palette.SNOW_WHITE
    """The colour beside the core, the lightest colour of the calendar."""

    CORE_WIDTH: ClassVar[float] = 1.0
    """The width of the core of a lead line, in points."""

    HALO_WIDTH: ClassVar[float] = 2.6
    """The width of the halo, in points: its edges lie outside the core."""

    EDGE_PAD: ClassVar[float] = 0.25
    """
    The space to keep free at the edge of a figure, in inches.

    The preview of a ``FigureSize.WIDE`` figure crops 0.15 in at the top and at the
    bottom, so this is a little more.
    """

    MARGIN: ClassVar[float] = 0.02
    """The space round the window in its axes, in heights of the window: the lead."""

    panes: Panes
    """The panes to paint."""

    def paint(
        self,
        axes: Axes,
        *,
        values: NDArray[np.float64],
        colormap: Colormap,
        norm: Normalize,
    ) -> PolyCollection:
        """
        Fill each pane with the colour of its value and draw the lead lines.

        The plot gets equal scales and no frame. Its limits leave a margin round the
        window, so that the lead lines on its edge are not clipped in half.

        :param axes: The axes to draw in.
        :param values: The value of each pane, shape ``(n,)``.
        :param colormap: The map from a normalised value to a colour.
        :param norm: The map from a value to the unit interval.
        :returns: The collection of the glass, to pass to a colour bar.
        :raises ValueError: If ``values`` does not have one entry for each pane.
        """
        if values.shape != (len(self.panes.rings),):
            raise ValueError(
                f"values must have shape ({len(self.panes.rings)},), got {values.shape}"
            )

        glass = PolyCollection(
            self.panes.rings,
            array=values,
            cmap=colormap,
            norm=norm,
            edgecolors="none",
            zorder=1,
        )
        axes.add_collection(glass)
        # The halo is drawn above the glass and below the core, by the z-order.
        for layer, (edge_colour, width) in enumerate(
            ((self.HALO_COLOUR, self.HALO_WIDTH), (self.CORE_COLOUR, self.CORE_WIDTH)),
            start=2,
        ):
            axes.add_collection(
                PolyCollection(
                    self.panes.rings,
                    facecolors="none",
                    edgecolors=edge_colour,
                    linewidths=width,
                    joinstyle="round",
                    zorder=layer,
                )
            )

        corners = np.concatenate(self.panes.rings)
        low, high = corners.min(axis=0), corners.max(axis=0)
        margin = self.MARGIN * (high[1] - low[1])
        axes.set_xlim(low[0] - margin, high[0] + margin)
        axes.set_ylim(low[1] - margin, high[1] + margin)
        axes.set_aspect("equal")
        axes.set_axis_off()
        return glass
