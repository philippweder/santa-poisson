"""Solve Laplace's equation on an exact annulus with a wavy datum, in IGA."""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import tyro

from advent.export.image_exporter import ImageExporter
from advent.style.style import Style
from annulus import Annulus
from garland import Garland
from isogeometric_solver import IsogeometricSolver
from sanity_check import SanityCheck
from wreath_figure import WreathFigure

logger = logging.getLogger(__name__)
"""The logger of this script."""


@dataclass(frozen=True, slots=True, kw_only=True)
class Parameters:
    """The parameters of one run of this script."""

    COARSENINGS: ClassVar[int] = SanityCheck.LEVELS - 1
    """The halvings of the element counts that the convergence study needs."""

    output_dir: Path = Path(__file__).resolve().parent / "output"
    """The folder the figure and its preview are written to."""

    inner_radius: float = 0.6
    """The radius of the inner circle, which carries the datum 0."""

    outer_radius: float = 1.0
    """The radius of the outer circle, which carries the garland."""

    waves: int = 5
    """
    The number of waves of the garland round the outer circle.

    The scale check is tuned to the default mesh: more waves than the default can need
    more ``angular_elements``, or the run stops with ``RuntimeError``.
    """

    angular_elements: int = 160
    """
    The elements round the ring; a multiple of 4 times ``2 ** COARSENINGS``.

    A mesh coarser than the default can fail the scale check.
    """

    radial_elements: int = 16
    """
    The elements across the ring; divisible by ``2 ** COARSENINGS``.

    A mesh coarser than the default can fail the scale check.
    """

    def __post_init__(self) -> None:
        """
        Refuse a ring or a mesh that the problem and its convergence study cannot use.

        :raises ValueError: If the radii or ``waves`` are refused by ``Annulus`` and
            ``Garland``, or an element count is not a multiple of the number that
            ``COARSENINGS`` halvings and the four quarters of the circle need.
        """
        angular_unit = Annulus.QUARTERS * 2**self.COARSENINGS
        if self.angular_elements % angular_unit:
            raise ValueError(
                f"angular_elements must be a multiple of {angular_unit}, "
                f"got {self.angular_elements}"
            )
        radial_unit = 2**self.COARSENINGS
        if self.radial_elements % radial_unit:
            raise ValueError(
                f"radial_elements must be a multiple of {radial_unit}, "
                f"got {self.radial_elements}"
            )
        # Both classes refuse a ring or a wave number that they cannot use.
        self.annulus.coarsened(self.COARSENINGS)
        _ = self.garland

    @property
    def annulus(self) -> Annulus:
        """The annulus at the resolution of the picture."""
        return Annulus(
            inner_radius=self.inner_radius,
            outer_radius=self.outer_radius,
            angular_elements=self.angular_elements,
            radial_elements=self.radial_elements,
        )

    @property
    def garland(self) -> Garland:
        """The problem of the picture."""
        return Garland(
            inner_radius=self.inner_radius,
            outer_radius=self.outer_radius,
            waves=self.waves,
        )


def main(params: Parameters) -> None:
    """
    Solve ``Δu = 0`` on an annulus with the datum ``sin(kθ)`` and draw the wreath.

    The exactness check and the scale check run first, and a failure of either stops
    the run before any file is written.

    :param params: The parameters of the run.
    :raises RuntimeError: If the solver misses the constant 1 by more than rounding
        explains, or the error against the exact solution falls at a lower order than
        the elements promise or is above the bound at the picture.
    """
    logger.info("running with %s", params)

    check = SanityCheck(annulus=params.annulus, garland=params.garland)
    exactness = check.check_exactness()
    logger.info(
        "exactness check passed: error %.3e of %.3e allowed",
        exactness.measured,
        exactness.allowed,
    )
    order, error = check.check_scale()
    logger.info(
        "scale check passed: order %.3f of at least %.3f, relative error %.3e of %.3e",
        order.measured,
        order.allowed,
        error.measured,
        error.allowed,
    )

    solver = IsogeometricSolver.on(params.annulus)
    solution = solver.solve_garland(params.garland.extension(solver.coordinates))

    Style.use()
    figure = WreathFigure(
        solver=solver,
        function=solution.function,
        annulus=params.annulus,
        garland=params.garland,
    ).figure()
    exporter = ImageExporter(output_dir=params.output_dir)
    exporter.png(figure, name="figure.png")
    exporter.preview(source="figure.png", name="preview.png")


if __name__ == "__main__":
    main(tyro.cli(Parameters))
