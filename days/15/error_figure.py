from dataclasses import dataclass
from typing import ClassVar

import jax
import numpy as np
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from numpy.typing import NDArray

from advent.style.figure_size import FigureSize
from advent.style.palette import Palette
from advent.style.style import Style
from grid_level import GridLevel
from v_cycle_stage import VCycleStage

jax.config.update("jax_enable_x64", True)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ErrorFigure:
    """
    One frame of the video: the correction of a level beside the error of the fine grid.

    The left panel draws the correction or the residual of the stage on the grid of its
    own level, one visible pixel for each point and the rim of the square included, on
    a colour range symmetric about 0 and fitted to that stage. The right panel draws
    the error on the finest grid on the fixed range ``+-max|e_0|`` of the starting
    error. Both use ``DIVERGING``, which shows the sign: negative values are blue,
    positive ones red and 0 is the white of the page, so the error melts into the page.

    The panels and colour bars sit at fixed places, in pixels, and the figure has no
    automatic layout: the width of a tick label changes from stage to stage, and a
    layout that follows it would make the panels jump from one frame to the next.
    """

    DIVERGING: ClassVar[LinearSegmentedColormap] = LinearSegmentedColormap.from_list(
        "advent-diverging", [Palette.NIGHT_BLUE, Palette.SNOW_WHITE, Palette.DEEP_RED]
    )
    """A diverging colour map from the palette: night blue, snow white, deep red."""

    PANEL_PX: ClassVar[float] = 560.0
    """The side of each square panel, in pixels."""

    LEFT_PX: ClassVar[float] = 50.0
    """The distance of the left panel from the left edge, in pixels."""

    STRIDE_PX: ClassVar[float] = 800.0
    """The distance between the left edges of the two panels, in pixels."""

    BOTTOM_PX: ClassVar[float] = 150.0
    """
    The distance of the panels from the bottom edge, in pixels.

    The space above them holds the two-line title. The preview of a ``FigureSize.WIDE``
    figure crops 30 px at the top and at the bottom, and the title stays inside.
    """

    BAR_OFFSET_PX: ClassVar[float] = 20.0
    """The gap between a panel and its colour bar, in pixels."""

    BAR_WIDTH_PX: ClassVar[float] = 24.0
    """The width of a colour bar, in pixels."""

    BAR_SHRINK: ClassVar[float] = 0.7
    """The height of a colour bar as a fraction of its panel, centred on it."""

    TITLE_SIZE: ClassVar[float] = 10.0
    """The font size of the two-line titles, in points: small enough for a panel."""

    stage: VCycleStage
    """The stage to draw."""

    levels: int
    """The number of grids; the finest is level ``levels``."""

    cycle: int
    """The number of the V-cycle the stage belongs to; 0 for the start."""

    cycles: int
    """The number of V-cycles of the video."""

    error_range: float
    """
    The largest absolute value of the starting error.

    It is the half range of the colour map on the right and the base of the ratio in
    the title.
    """

    def __post_init__(self) -> None:
        """
        Refuse a negative cycle number and a range that is not positive.

        :raises ValueError: If ``cycle`` is negative, ``cycles`` is below 1, or
            ``error_range`` is not positive.
        """
        if self.cycle < 0 or self.cycles < 1:
            raise ValueError(
                f"need cycle >= 0 and cycles >= 1, got {self.cycle} and {self.cycles}"
            )
        # Written as a negation, so that a NaN range is refused too.
        if not self.error_range > 0.0:
            raise ValueError(f"error_range must be positive, got {self.error_range}")

    def figure(self) -> Figure:
        """
        Draw the two panels.

        :returns: The figure, ``FigureSize.WIDE`` at the dpi of the style.
        """
        figure = Style.figure(FigureSize.WIDE)
        figure.set_layout_engine("none")
        width, height = (size * Style.DPI for size in figure.get_size_inches())
        panels = [
            figure.add_axes(
                (
                    (self.LEFT_PX + index * self.STRIDE_PX) / width,
                    self.BOTTOM_PX / height,
                    self.PANEL_PX / width,
                    self.PANEL_PX / height,
                )
            )
            for index in range(2)
        ]
        left, right = panels

        grid = GridLevel(level=self.stage.level)
        self._draw(
            left,
            grid=grid,
            values=self.stage.values,
            peak=float(np.max(np.abs(np.asarray(self.stage.values)))),
        )
        left.set_title(
            f"level {self.stage.level} of {self.levels}: "
            f"{grid.size} by {grid.size} points\n{self._what()}",
            fontsize=self.TITLE_SIZE,
        )

        self._draw(
            right,
            grid=GridLevel(level=self.levels),
            values=self.stage.iterate,
            peak=self.error_range,
        )
        ratio = float(np.max(np.abs(np.asarray(self.stage.iterate)))) / self.error_range
        right.set_title(
            "error $e$ on the finest grid\n"
            f"cycle {self.cycle} of {self.cycles}, "
            rf"$\max|e|$ = {ratio:.1e} of start",
            fontsize=self.TITLE_SIZE,
        )
        return figure

    @staticmethod
    def pixels(figure: Figure) -> NDArray[np.uint8]:
        """
        Draw it on an Agg canvas and read it back.

        :param figure: The figure to draw, from ``ErrorFigure.figure``.
        :returns: The pixels, shape ``(900, 1600, 3)``, RGB, ``uint8``.
        """
        canvas = FigureCanvasAgg(figure)
        canvas.draw()
        return np.asarray(canvas.buffer_rgba())[..., :3].copy()

    def _draw(
        self, axes: Axes, *, grid: GridLevel, values: jax.Array, peak: float
    ) -> None:
        """
        Draw one field with its rim and a colour bar.

        :param axes: The axes to draw in, a square of ``PANEL_PX`` pixels.
        :param grid: The grid that the field lives on; its points are at ``i h``.
        :param values: The field at the interior points, shape ``(n, n)``, the first
            index along ``x``.
        :param peak: The half range of the colour map.
        """
        low, high = -0.5 * grid.spacing, 1.0 + 0.5 * grid.spacing
        image = axes.imshow(
            grid.embed(values).T,
            origin="lower",
            extent=(low, high, low, high),
            interpolation="nearest",
            cmap=self.DIVERGING,
            vmin=-peak,
            vmax=peak,
        )
        figure = axes.figure
        width = figure.get_size_inches()[0] * Style.DPI
        place = axes.get_position()
        bar = figure.add_axes(
            (
                place.x1 + self.BAR_OFFSET_PX / width,
                place.y0 + 0.5 * (1.0 - self.BAR_SHRINK) * place.height,
                self.BAR_WIDTH_PX / width,
                self.BAR_SHRINK * place.height,
            )
        )
        figure.colorbar(image, cax=bar, ticks=[-peak, 0.0, peak], format="%.2g")
        # A frame without ticks: the rim is the white of the page.
        axes.set_xticks([])
        axes.set_yticks([])
        for spine in axes.spines.values():
            spine.set_visible(True)

    def _what(self) -> str:
        """
        Name what the left panel shows at this stage.

        :returns: A short phrase.
        """
        match self.stage.kind:
            case VCycleStage.Kind.START:
                return "residual of the start"
            case VCycleStage.Kind.PRE_SMOOTHED:
                return "residual after pre-smoothing"
            case VCycleStage.Kind.COARSE_SOLVED:
                return "correction from the exact solve"
            case VCycleStage.Kind.POST_SMOOTHED:
                if self.stage.level == self.levels:
                    return "error after post-smoothing"
                return "correction after post-smoothing"
