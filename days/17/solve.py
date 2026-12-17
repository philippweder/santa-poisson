"""Homogenise a Nordic sweater: a fine knit coefficient against its periodic average."""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import dolfinx.fem
import dolfinx.mesh
import tyro
import ufl
from mpi4py import MPI

from advent.export.image_exporter import ImageExporter
from advent.style.style import Style
from boundary_check import BoundaryCheck
from bump_source import BumpSource
from cell_conditions_check import CellConditionsCheck
from cell_problem import CellProblem
from energy_check import EnergyCheck
from knit_coefficient import KnitCoefficient
from laminate_check import LaminateCheck
from poisson_solver import PoissonSolver
from sweater_figure import SweaterFigure

logger = logging.getLogger(__name__)
"""The logger of this script."""


@dataclass(frozen=True, slots=True, kw_only=True)
class Parameters:
    """The parameters of one run of this script."""

    MIN_CELLS_PER_STITCH: ClassVar[int] = 2
    """
    The smallest side of a stitch in mesh squares.

    A choice of the Specification of the day: a stitch is a block of at least 2 by 2
    mesh squares, so that an interface between stitches is not on every mesh line.
    """

    MIN_STITCHES: ClassVar[int] = 6
    """
    The smallest number of stitches along a side of the cell; a heuristic.

    The snowflake loses its arms below half of its 12 stitches. The checks need no
    such limit, but the zero-mean check cannot run at 2 stitches of 2 squares each.
    """

    MAX_FINE_CELLS: ClassVar[int] = 300
    """
    The most mesh squares along a side of the fine mesh; a heuristic.

    The fine solve factorises a matrix with about the square of this many unknowns.
    """

    LOW: ClassVar[float] = 1.0
    """The coefficient of the background; the snowflake is ``contrast`` times this."""

    MIN_CONTRAST: ClassVar[float] = 10.0
    """The smallest ratio of the two stitch values: below it the knit hardly shows."""

    MAX_CONTRAST: ClassVar[float] = 100.0
    """
    The largest ratio of the two stitch values.

    From ``MIN_CONTRAST`` to this value the allowed values of every check stay below
    ``1e-4`` of what they guard, a tenth of a 1.001 break; each check says why.
    """

    output_dir: Path = Path(__file__).resolve().parent / "output"
    """The folder the figure and its preview are written to."""

    cells_per_period: int = 24
    """The number of mesh squares along a side of the unit cell, ``n_c``."""

    cells_per_stitch: int = 2
    """The side of a stitch in mesh squares, ``s``; not below the minimum above."""

    periods: int = 8
    """The number of periods along a side of the sweater, ``m = 1 / ε``."""

    contrast: float = 30.0
    """The ratio ``a_hi / a_lo`` of the snowflake to the background."""

    def __post_init__(self) -> None:
        """
        Refuse values that the cell, the fine mesh or the checks cannot use.

        :raises ValueError: If ``cells_per_stitch`` is below ``MIN_CELLS_PER_STITCH``,
            ``cells_per_period`` is not a multiple of it with at least ``MIN_STITCHES``
            stitches, ``periods`` is below 1, ``periods * cells_per_period`` is above
            ``MAX_FINE_CELLS``, or ``contrast`` is outside the range from
            ``MIN_CONTRAST`` to ``MAX_CONTRAST``.
        """
        if self.cells_per_stitch < self.MIN_CELLS_PER_STITCH:
            raise ValueError(
                f"cells_per_stitch must be at least {self.MIN_CELLS_PER_STITCH}, "
                f"got {self.cells_per_stitch}, as the Specification of the day requires"
            )
        if self.cells_per_period % self.cells_per_stitch != 0:
            raise ValueError(
                f"cells_per_period {self.cells_per_period} must be a multiple of "
                f"cells_per_stitch {self.cells_per_stitch}: the laminate check needs "
                "its interfaces on mesh lines"
            )
        if self.stitches < self.MIN_STITCHES:
            raise ValueError(
                f"the period needs at least {self.MIN_STITCHES} stitches along a "
                f"side, got {self.stitches}: the snowflake motif is drawn from 12, and "
                "fewer than half of them loses its arms"
            )
        if self.periods < 1:
            raise ValueError(f"periods must be at least 1, got {self.periods}")
        if self.fine_cells > self.MAX_FINE_CELLS:
            raise ValueError(
                f"periods * cells_per_period must be at most {self.MAX_FINE_CELLS}, "
                f"got {self.fine_cells}: beyond it the allowed values of the energy "
                "check are not shown to stay below the scale error it must see"
            )
        if not self.MIN_CONTRAST <= self.contrast <= self.MAX_CONTRAST:
            raise ValueError(
                f"contrast must be in [{self.MIN_CONTRAST}, {self.MAX_CONTRAST}], "
                f"got {self.contrast}: outside it the laminate, energy and cell "
                "checks are not shown to see a scale error of 0.1 %"
            )

    @property
    def stitches(self) -> int:
        """The number of stitches along a side of the unit cell."""
        return self.cells_per_period // self.cells_per_stitch

    @property
    def fine_cells(self) -> int:
        """The number of mesh squares along a side of the fine mesh."""
        return self.periods * self.cells_per_period

    @property
    def high(self) -> float:
        """The coefficient on the snowflake."""
        return self.contrast * self.LOW


def main(params: Parameters) -> None:
    """
    Solve a fine and a homogenised Poisson problem on a sweater and draw both.

    The exactness check of the laminate runs first, then the energy checks of the
    fine and the homogenised problems, then the checks of the conditions that the
    solvers impose. A failure of any stops the run before any file is written.

    :param params: The parameters of the run.
    :raises RuntimeError: If a check fails or cannot run.
    """
    logger.info("running with %s", params)

    laminate = LaminateCheck(
        low=Parameters.LOW,
        high=params.high,
        stitches=params.stitches,
        cells_per_stitch=params.cells_per_stitch,
    ).verify()
    logger.info(
        "laminate check passed: error %.3e of %.3e allowed",
        laminate.error,
        laminate.allowed,
    )

    knit = KnitCoefficient.snowflake(
        stitches=params.stitches,
        low=Parameters.LOW,
        high=params.high,
        cells_per_stitch=params.cells_per_stitch,
    )
    cell = CellProblem(coefficient=knit).solve()
    logger.info("homogenised matrix A* = %s", cell.matrix.tolist())

    mesh = dolfinx.mesh.create_unit_square(
        MPI.COMM_WORLD,
        params.fine_cells,
        params.fine_cells,
        dolfinx.mesh.CellType.triangle,
    )
    solver = PoissonSolver.on(mesh)
    source = BumpSource().expression(ufl.SpatialCoordinate(mesh))
    coefficient = knit.function(mesh, periods=params.periods)
    fine_matrix = coefficient * ufl.Identity(mesh.geometry.dim)
    homogenised_matrix = dolfinx.fem.Constant(mesh, cell.matrix)
    fine = solver.solve(coefficient=fine_matrix, source=source)
    homogenised = solver.solve(coefficient=homogenised_matrix, source=source)

    for label, matrix, solution in (
        ("fine", fine_matrix, fine),
        ("homogenised", homogenised_matrix, homogenised),
    ):
        energy = EnergyCheck(solver=solver, label=label).verify(
            coefficient=matrix, source=source, solution=solution
        )
        logger.info(
            "energy check of the %s problem passed: energy %.9e, work %.9e, "
            "%.3e allowed",
            label,
            energy.energy,
            energy.work,
            energy.allowed,
        )

    conditions = CellConditionsCheck().verify(cell)
    logger.info(
        "cell checks passed: pairing %.3e and mean %.3e (both of %.3e allowed), "
        "asymmetry %.3e, bounds excess %.3e and %.3e",
        conditions.pairing,
        conditions.mean,
        conditions.allowed,
        conditions.asymmetry,
        conditions.reuss_excess,
        conditions.voigt_excess,
    )
    for label, solution in (("fine", fine), ("homogenised", homogenised)):
        boundary = BoundaryCheck(solver=solver, label=label).verify(solution)
        logger.info(
            "boundary check of the %s problem passed: %.3e of %.3e allowed",
            label,
            boundary.error,
            boundary.allowed,
        )

    distance = solver.distance(fine, homogenised)
    logger.info("relative L2 distance of the two solutions: %.4f", distance)

    Style.use()
    figure = SweaterFigure(
        coefficient=coefficient, fine=fine, homogenised=homogenised, distance=distance
    ).draw()
    exporter = ImageExporter(output_dir=params.output_dir)
    exporter.png(figure, name="figure.png")
    exporter.preview(source="figure.png", name="preview.png")


if __name__ == "__main__":
    main(tyro.cli(Parameters))
