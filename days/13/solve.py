"""Light a star from outside with the method of fundamental solutions and draw it."""

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import numpy as np
import tyro

from advent.export.image_exporter import ImageExporter
from advent.shapes.star import Star
from advent.style.style import Style
from boundary_data import BoundaryData
from fundamental_solutions import FundamentalSolutions
from light_figure import LightFigure
from light_string import LightString
from sanity_check import SanityCheck

logger = logging.getLogger(__name__)
"""The logger of this script."""


@dataclass(frozen=True, slots=True, kw_only=True)
class Parameters:
    """The parameters of one run of this script."""

    MIN_SOURCES: ClassVar[int] = 10
    """
    The fewest lights; a policy choice, since fewer do not light a star.

    A string this thin is still refused, loudly, by the scale check of
    ``SanityCheck``: its tolerance needs more lights than this floor.
    """

    MAX_DISTANCE: ClassVar[float] = 0.06
    """
    The largest distance of the lights from the star, a policy choice.

    The checks guard the solver, not the picture's own fit, which loses accuracy as
    the lights move away; lights too close fail the scale check.
    """

    MIN_GRID: ClassVar[int] = 50
    """The fewest grid points per axis; a policy choice: fewer do not show the star."""

    OUTLINE_POINTS: ClassVar[int] = 1000
    """The points that draw the outline of the star, a multiple of its 10 corners."""

    output_dir: Path = Path(__file__).resolve().parent / "output"
    """The folder the figure and its preview are written to."""

    sources: int = 120
    """The number ``N`` of lights; the star is sampled at twice as many points."""

    distance: float = 0.05
    """The distance of the lights from the star, with its larger side 1."""

    grid: int = 400
    """The number of grid points along each axis of the picture."""

    def __post_init__(self) -> None:
        """
        Refuse a string of lights or a grid that the picture cannot use.

        :raises ValueError: If ``sources`` is below ``MIN_SOURCES``, ``distance`` is
            not in the range from 0 to ``MAX_DISTANCE``, or ``grid`` is below
            ``MIN_GRID``.
        """
        if self.sources < self.MIN_SOURCES:
            raise ValueError(
                f"sources must be at least {self.MIN_SOURCES}, got {self.sources}"
            )
        if not (
            math.isfinite(self.distance) and 0.0 < self.distance <= self.MAX_DISTANCE
        ):
            raise ValueError(
                f"distance must be in (0, {self.MAX_DISTANCE}], got {self.distance}"
            )
        if self.grid < self.MIN_GRID:
            raise ValueError(f"grid must be at least {self.MIN_GRID}, got {self.grid}")


def main(params: Parameters) -> None:
    """
    Solve ``Δu = 0`` in a star with the data ``cos(5 θ)`` and draw the result.

    The solution is a sum of logarithms of the distance to lights outside the star,
    fitted to the data at points of the boundary. The exactness check and the scale
    check run first, and the figure is written only if both pass.

    :param params: The parameters of the run.
    :raises RuntimeError: If the fit is rank deficient, or a sanity check fails; see
        ``FundamentalSolutions.fit`` and ``SanityCheck``.
    """
    logger.info("running with %s", params)

    lights = LightString(
        polygon=Star().build().polygon,
        light_count=params.sources,
        distance=params.distance,
    )
    basis = FundamentalSolutions(sources=lights.lights)
    grid = lights.interior_grid(resolution=params.grid)

    for outcome in SanityCheck(lights=lights, basis=basis, grid=grid.points).run():
        logger.info(
            "%s check passed: %.3e of %.3e allowed",
            outcome.name,
            outcome.measured,
            outcome.allowed,
        )

    data = BoundaryData(centre=lights.centroid)
    fit = basis.fit(lights.collocation, data.cosine(lights.collocation))
    outline = lights.boundary(Parameters.OUTLINE_POINTS)
    residual = float(
        np.max(np.abs(basis.evaluate(fit.coefficients, outline) - data.cosine(outline)))
    )
    logger.info(
        "fit: rank %d, condition %.3e, largest boundary residual %.3e",
        fit.rank,
        fit.condition,
        residual,
    )

    Style.use()
    figure = LightFigure(
        outline=outline,
        data=data.cosine(outline),
        lights=lights.lights,
        grid=grid,
        solution=basis.evaluate(fit.coefficients, grid.points),
    ).draw()
    exporter = ImageExporter(output_dir=params.output_dir)
    exporter.png(figure, name="figure.png")
    exporter.preview(source="figure.png", name="preview.png")


if __name__ == "__main__":
    main(tyro.cli(Parameters))
