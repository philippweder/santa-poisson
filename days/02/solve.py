"""Solve the periodic Poisson problem for a snowflake source and draw gift wrap."""

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import numpy as np
import tyro
from matplotlib import patheffects
from matplotlib.figure import Figure
from numpy.typing import NDArray

from advent.export.image_exporter import ImageExporter
from advent.style.colormap import Colormap
from advent.style.figure_size import FigureSize
from advent.style.palette import Palette
from advent.style.style import Style
from fourier_mode_check import FourierModeCheck
from fourier_poisson_solver import FourierPoissonSolver
from snowflake_source import SnowflakeSource

logger = logging.getLogger(__name__)
"""The logger of this script."""


@dataclass(frozen=True, slots=True, kw_only=True)
class Parameters:
    """The parameters of one run of this script."""

    TILES: ClassVar[int] = 3
    """The number of periods of the solution along each axis of the picture."""

    CONTOUR_LEVELS: ClassVar[int] = 9
    """The number of contour levels asked of matplotlib, which picks up to one more."""

    EDGE_PAD: ClassVar[float] = 0.25
    """
    The space to keep free at the edge of the figure, in inches.

    The preview of a ``FigureSize.WIDE`` figure crops 0.15 in at the top and at the
    bottom, so this is a little more, as on day 03.
    """

    MIN_N: ClassVar[int] = 16
    """
    The smallest grid, a policy choice and not a derived bound.

    The modes of the sanity check need ``n > 6``. Below ``MIN_N`` the snowflake, about
    ten grid spacings wide, is too coarse to look like one.
    """

    output_dir: Path = Path(__file__).resolve().parent / "output"
    """The folder the figure and its preview are written to."""
    n: int = 256
    """The number of grid points along each axis of the periodic unit cell."""
    smoothing: float = 3.0
    """The width of the transition of the source indicator, in grid spacings."""

    def __post_init__(self) -> None:
        """
        Refuse a grid that is too coarse and a smoothing width that is not positive.

        :raises ValueError: If ``n`` is below ``MIN_N``, or ``smoothing`` is not finite
            and positive.
        """
        if self.n < self.MIN_N:
            raise ValueError(f"n must be at least {self.MIN_N}, got {self.n}")
        if not (math.isfinite(self.smoothing) and self.smoothing > 0.0):
            raise ValueError(
                f"smoothing must be finite and positive, got {self.smoothing}"
            )


def _gift_wrap(
    solution: NDArray[np.float64],
    *,
    source: NDArray[np.float64],
    tiles: int,
    levels: int,
) -> Figure:
    """
    Draw the ``source`` and the ``solution`` side by side, both tiled like gift wrap.

    The left panel uses the cold map; the right one uses the warm map and draws the
    contour lines. Each panel has its own colour bar.

    :param solution: The samples at ``(i / n, j / n)``, shape ``(n, n)``, the first
        index along ``x``.
    :param source: The samples of the source at the same points, in [0, 1].
    :param tiles: The number of copies along each axis.
    :param levels: The number of contour levels.
    :returns: The figure.
    """
    n = solution.shape[0]
    wrap = np.tile(solution, (tiles, tiles))
    coordinate = np.arange(tiles * n) / n
    # A pixel is centred on its sample, so each panel spans exactly ``tiles`` periods.
    low, high = -0.5 / n, tiles - 0.5 / n
    extent = (low, high, low, high)

    figure = Style.figure(FigureSize.WIDE)
    figure.set_layout_engine(
        "constrained", h_pad=Parameters.EDGE_PAD, w_pad=Parameters.EDGE_PAD
    )
    left, axes = figure.subplots(1, 2)

    source_image = left.imshow(
        np.tile(source, (tiles, tiles)).T,
        origin="lower",
        extent=extent,
        cmap=Colormap.COLD.value,
        vmin=0.0,
        vmax=1.0,
    )
    left.set_title(r"source $f$")
    left.set_axis_off()
    figure.colorbar(source_image, ax=left, shrink=0.7, ticks=[0.0, 1.0], format="%g")

    solution_image = axes.imshow(
        wrap.T,
        origin="lower",
        extent=extent,
        cmap=Colormap.WARM.value,
    )
    lines = axes.contour(
        coordinate,
        coordinate,
        wrap.T,
        levels=levels,
        colors=Palette.NIGHT_BLUE.value,
        linewidths=1.0,
        negative_linestyles="solid",
    )
    # A dark line vanishes on the dark end of the map; a light halo keeps it readable.
    lines.set_path_effects(
        [patheffects.withStroke(linewidth=2.6, foreground=Palette.SNOW_WHITE.value)]
    )
    axes.set_title(r"solution $u$")
    axes.set_axis_off()
    figure.colorbar(solution_image, ax=axes, shrink=0.7)
    return figure


def main(params: Parameters) -> None:
    """
    Solve ``-Δu = f - mean(f)`` for a snowflake source and save the tiled solution.

    The solver is checked against manufactured Fourier modes, with and without a
    constant added to the source, and the figure is written only if both checks pass.

    :param params: The parameters of the run.
    :raises RuntimeError: If the solver misses an exact mode by more than the bound
        derived in ``FourierModeCheck``, or a constant added to the source moves the
        solution by more than the bound derived there.
    """
    logger.info("running with %s", params)

    solver = FourierPoissonSolver(n=params.n)
    check = FourierModeCheck(solver=solver)
    worst = check.verify()
    logger.info("the Fourier mode check passed, largest error %.3e", worst)
    offset_error = check.verify_offset()
    logger.info("the constant offset check passed, error %.3e", offset_error)

    source = SnowflakeSource(n=params.n, smoothing=params.smoothing).sample()
    solution = solver.solve(source)

    Style.use()
    figure = _gift_wrap(
        solution,
        source=source,
        tiles=Parameters.TILES,
        levels=Parameters.CONTOUR_LEVELS,
    )
    exporter = ImageExporter(output_dir=params.output_dir)
    exporter.png(figure, name="figure.png")
    exporter.preview(source="figure.png", name="preview.png")


if __name__ == "__main__":
    main(tyro.cli(Parameters))
