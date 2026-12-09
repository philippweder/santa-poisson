"""Cut a Koch snowflake out of a background mesh and solve the Poisson problem in it."""

import logging
from dataclasses import dataclass
from pathlib import Path

import dolfinx
import tyro
from dolfinx import fem

from advent.export.image_exporter import ImageExporter
from advent.shapes.koch_snowflake import KochSnowflake
from cut_check import CutCheck
from cut_domain import CutDomain
from cut_figure import CutFigure
from cut_solver import CutSolver

logger = logging.getLogger(__name__)
"""The logger of this script."""


@dataclass(frozen=True, slots=True, kw_only=True)
class Parameters:
    """The parameters of one run of this script."""

    output_dir: Path = Path(__file__).resolve().parent / "output"
    """The folder the figure and its preview are written to."""

    mesh_size: float = 0.008
    """
    The edge length of the squares of the background mesh, the snowflake being 1 high.

    At most a quarter of the shortest side of the snowflake. A size that puts nodes
    on its boundary, 0.005 for one, is refused later, by ``CutDomain.build``.
    """

    def __post_init__(self) -> None:
        """
        Refuse a mesh size that would flatten the bumps of the snowflake.

        :raises ValueError: If ``mesh_size`` is not positive, or is above a quarter of
            the shortest side of the snowflake, ``CutDomain.largest_size``.
        """
        largest = CutDomain.largest_size(KochSnowflake().build())
        if not 0.0 < self.mesh_size <= largest:
            raise ValueError(
                f"mesh_size must be positive and at most {largest}, a quarter of the "
                f"shortest side of the snowflake, got {self.mesh_size}"
            )


def main(params: Parameters) -> None:
    """
    Solve ``-Δu = 1`` in a Koch snowflake cut out of a square, and draw the cut.

    The two checks of ``CutCheck`` run first, and a failure of either stops the run
    before any file is written. Neither tests the ghost penalty.

    :param params: The parameters of the run.
    :raises ValueError: If ``CutDomain.build`` refuses the background mesh, because
        nodes of it lie on the boundary of the snowflake.
    :raises RuntimeError: If the exactness check finds a larger error than rounding
        explains, or cannot bound that error, or if the scale check finds a larger gap
        between the two sides of its identity than rounding explains, or cannot bound
        that gap.
    """
    logger.info("running with %s", params)

    domain = CutDomain.build(KochSnowflake().build(), cell_size=params.mesh_size)
    solver = CutSolver(domain=domain)
    check = CutCheck(solver=solver)

    exactness = check.exactness()
    # Written as a negation, so that a NaN error fails the check.
    if not exactness.measured <= exactness.allowed:
        raise RuntimeError(
            f"exactness check failed: the largest nodal error is "
            f"{exactness.measured:.3e}, the allowed error is {exactness.allowed:.3e}"
        )
    logger.info(
        "exactness check passed: error %.3e of %.3e allowed",
        exactness.measured,
        exactness.allowed,
    )

    source = fem.Constant(domain.mesh, dolfinx.default_scalar_type(1.0))
    datum = fem.Constant(domain.mesh, dolfinx.default_scalar_type(0.0))
    solution = solver.solve(source=source, datum=datum)

    scale = check.scale(solved=solution, source=source)
    # Written as a negation, so that a NaN gap fails the check.
    if not scale.measured <= scale.allowed:
        raise RuntimeError(
            f"scale check failed: the two sides differ by {scale.measured:.3e}, "
            f"the allowed gap is {scale.allowed:.3e}"
        )
    logger.info(
        "scale check passed: gap %.3e of %.3e allowed", scale.measured, scale.allowed
    )

    figure = CutFigure(domain=domain, solution=solution).draw()
    exporter = ImageExporter(output_dir=params.output_dir)
    exporter.png(figure, name="figure.png")
    exporter.preview(source="figure.png", name="preview.png")


if __name__ == "__main__":
    main(tyro.cli(Parameters))
