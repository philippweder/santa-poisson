"""Solve the Poisson problem for a star-shaped source by finite differences."""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import numpy as np
import tyro
from matplotlib.figure import Figure
from matplotlib.patheffects import withStroke
from numpy.typing import NDArray

from advent.export.image_exporter import ImageExporter
from advent.shapes.shape import Shape
from advent.shapes.star import Star
from advent.style.colormap import Colormap
from advent.style.figure_size import FigureSize
from advent.style.palette import Palette
from advent.style.style import Style
from eigenfunction_check import EigenfunctionCheck
from grid_poisson import GridPoisson

logger = logging.getLogger(__name__)
"""The logger of this script."""


@dataclass(frozen=True, slots=True, kw_only=True)
class Parameters:
    """The parameters of one run of this script."""

    MIN_N: ClassVar[int] = 31
    """The fewest interior points per direction: the star spans 22 cells or more."""

    STAR_SIZE: ClassVar[float] = 0.7
    """The width of the star, in units of the side of the square."""

    SMOOTHING_CELLS: ClassVar[float] = 3.0
    """The length scale of the tanh blend of the source at the star, in spacings."""

    output_dir: Path = Path(__file__).resolve().parent / "output"
    """The folder the figure and its preview are written to."""
    n: int = 255
    """The number of interior grid points per direction."""

    def __post_init__(self) -> None:
        """
        Refuse a grid too coarse to resolve the star.

        :raises ValueError: If ``n`` is below ``MIN_N``.
        """
        if self.n < self.MIN_N:
            raise ValueError(f"n must be at least {self.MIN_N}, got {self.n}")


def star_source(grid: GridPoisson) -> tuple[Shape, NDArray[np.float64]]:
    """
    Return the star, centred in the unit square, and its smoothed indicator.

    :param grid: The grid, whose interior nodes carry the indicator.
    :returns: The star, and its indicator at the nodes, shape ``(n, n)``, with the
        smoothing width of ``Parameters.SMOOTHING_CELLS`` spacings.
    """
    star = Star().build().scaled(Parameters.STAR_SIZE).translated(dx=0.5, dy=0.5)
    width = Parameters.SMOOTHING_CELLS * grid.spacing
    return star, star.indicator(grid.nodes(), width=width)


def draw(star: Shape, grid: GridPoisson, solution: NDArray[np.float64]) -> Figure:
    """
    Draw ``solution`` as filled contours and lines, with the outline of ``star``.

    :param star: The star that the source is the indicator of.
    :param grid: The grid of the nodal values.
    :param solution: The values of ``u`` at the interior nodes, shape ``(n, n)``.
    :returns: The figure.
    """
    figure = Style.figure(FigureSize.WIDE)
    # The preview crops the top and bottom; the pad keeps the tick labels inside it.
    figure.get_layout_engine().set(h_pad=0.2)
    axes = figure.subplots()
    line = np.linspace(0.0, 1.0, grid.n + 2)
    values = np.pad(solution, 1).T
    filled = axes.contourf(line, line, values, levels=64, cmap=Colormap.WARM.value)
    halo = [withStroke(linewidth=3.0, foreground=Palette.SNOW_WHITE.value)]
    lines = axes.contour(line, line, values, levels=12, colors=Palette.NIGHT_BLUE.value)
    lines.set_path_effects(halo)
    axes.plot(
        *star.polygon.exterior.xy,
        color=Palette.FOREST_GREEN.value,
        linewidth=2.0,
        path_effects=halo,
    )
    axes.set_aspect("equal")
    axes.set_xlabel("x")
    axes.set_ylabel("y")
    figure.colorbar(filled, cax=axes.inset_axes((1.04, 0.0, 0.04, 1.0)), label="u")
    return figure


def main(params: Parameters) -> None:
    """
    Solve ``-Δu = f`` for a star-shaped source and save the figure with its preview.

    :param params: The parameters of the run.
    :raises RuntimeError: If the sanity check fails; nothing is written then.
    """
    logger.info("running with %s", params)

    grid = GridPoisson(n=params.n)
    EigenfunctionCheck(grid=grid).verify()

    star, source = star_source(grid)
    solution = grid.solve(source)

    Style.use()
    exporter = ImageExporter(output_dir=params.output_dir)
    exporter.png(draw(star, grid, solution), name="figure.png")
    exporter.preview(source="figure.png", name="preview.png")


if __name__ == "__main__":
    main(tyro.cli(Parameters))
