"""Solve a Poisson problem around snowflake inclusions by a multiscale method."""

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import tyro

from advent.export.image_exporter import ImageExporter
from advent.style.style import Style
from dolfinx_system import DolfinxSystem
from fine_problem import FineProblem
from galerkin_check import GalerkinCheck
from imposed_conditions_check import ImposedConditionsCheck
from lamp_source import LampSource
from local_equations_check import LocalEquationsCheck
from msfem_solver import MsfemSolver
from multiscale_figure import MultiscaleFigure
from multiscale_mesh import MultiscaleMesh
from partition_of_unity_check import PartitionOfUnityCheck
from snowflake_field import SnowflakeField

logger = logging.getLogger(__name__)
"""The logger of this script."""


@dataclass(frozen=True, slots=True, kw_only=True)
class Parameters:
    """The parameters of one run of this script."""

    MIN_COARSE_CELLS: ClassVar[int] = 4
    """
    The fewest coarse squares along a side.

    A choice: the figure sums basis functions of interior vertices two squares or
    more apart, and 4 squares leave room for a figure with one.
    """

    MAX_FINE_CELLS: ClassVar[int] = 384
    """
    The most fine squares along a side of the unit square; a heuristic.

    The reference solve factorises a matrix of about the square of this many unknowns,
    and the allowed values of the checks stay below ``1e-4`` of what they guard.
    """

    MIN_CELLS_ACROSS_ARM: ClassVar[float] = 2.0
    """
    The fewest fine cells across an arm of a snowflake; a heuristic.

    The Specification asks for several, and the defaults give 2.7. A strip two cells
    wide holds a whole fine square wherever it lies; a slanted arm is a guess.
    """

    MIN_CONTRAST: ClassVar[float] = 10.0
    """The smallest contrast: below it a missing snowflake shifts the basis little."""

    MAX_CONTRAST: ClassVar[float] = 1.0e3
    """
    The largest contrast.

    Up to it the allowed values of every check of the day stay below ``1e-4`` of what
    each guards, a tenth of the 0.1 % break the checks must see; each check says why.
    """

    output_dir: Path = Path(__file__).resolve().parent / "output"
    """The folder the figure and its preview are written to."""

    coarse_cells: int = 8
    """The number of coarse squares along a side, ``N``."""

    refinement: int = 48
    """The number of fine squares along a side of a coarse square, ``r``."""

    contrast: float = 1.0e3
    """The conductivity of a snowflake relative to the background, ``a_inc``."""

    inclusions: int = 12
    """The number of snowflakes, each in a coarse square of its own."""

    diameter: float = 0.75
    """The diameter of a snowflake, in coarse squares."""

    seed: int = 18
    """The seed of the random placement of the snowflakes."""

    def __post_init__(self) -> None:
        """
        Refuse values that the meshes, the snowflakes or the checks cannot use.

        :raises ValueError: If ``coarse_cells`` is below ``MIN_COARSE_CELLS``;
            ``refinement`` is below 1; ``inclusions`` is not from 1 to the number of
            coarse squares; a snowflake of ``diameter`` does not fit its square with
            the margin of ``SnowflakeField``; ``refinement`` and ``diameter`` leave an
            arm narrower than ``MIN_CELLS_ACROSS_ARM`` fine cells;
            ``coarse_cells * refinement`` is above ``MAX_FINE_CELLS``; or ``contrast``
            is outside the range from ``MIN_CONTRAST`` to ``MAX_CONTRAST``.
        """
        if self.coarse_cells < self.MIN_COARSE_CELLS:
            raise ValueError(
                f"coarse_cells must be at least {self.MIN_COARSE_CELLS}, got "
                f"{self.coarse_cells}: the figure sums basis functions of vertices "
                "two squares apart"
            )
        if self.refinement < 1:
            raise ValueError(f"refinement must be at least 1, got {self.refinement}")
        if not 1 <= self.inclusions <= self.coarse_cells**2:
            raise ValueError(
                f"inclusions must be from 1 to {self.coarse_cells**2}, got "
                f"{self.inclusions}: each snowflake has a coarse square of its own, "
                "and the local equations check needs one to see a missing snowflake"
            )
        if not (
            math.isfinite(self.diameter)
            and 0.0
            < SnowflakeField.circumradius(self.diameter)
            <= 0.5 - SnowflakeField.MARGIN
        ):
            raise ValueError(
                f"a snowflake of diameter {self.diameter} must fit in a coarse square "
                f"at {SnowflakeField.MARGIN} of a square from its edges, which needs "
                f"a circumscribed radius of at most {0.5 - SnowflakeField.MARGIN}"
            )
        unit = SnowflakeField.arm_width(1.0)
        if not self.arm_cells >= self.MIN_CELLS_ACROSS_ARM:
            # The needed product is rounded up and the given one down, so that the
            # message never shows the given product as enough.
            needed = math.ceil(100.0 * self.MIN_CELLS_ACROSS_ARM / unit) / 100.0
            given = math.floor(100.0 * self.refinement * self.diameter) / 100.0
            raise ValueError(
                f"an arm is {self.arm_cells:.2f} fine cells wide, below "
                f"{self.MIN_CELLS_ACROSS_ARM}, too thin to resolve: refinement * "
                f"diameter must be at least {needed:.2f}, got {given:.2f}; "
                f"refinement is at most {self.MAX_FINE_CELLS // self.coarse_cells} "
                f"for coarse_cells={self.coarse_cells}"
            )
        if self.fine_cells > self.MAX_FINE_CELLS:
            raise ValueError(
                f"coarse_cells * refinement must be at most {self.MAX_FINE_CELLS}, got "
                f"{self.fine_cells}: beyond it the allowed values of the partition of "
                "unity and Galerkin checks are not shown to stay below the errors "
                "they must see"
            )
        if not self.MIN_CONTRAST <= self.contrast <= self.MAX_CONTRAST:
            raise ValueError(
                f"contrast must be in [{self.MIN_CONTRAST}, {self.MAX_CONTRAST}], got "
                f"{self.contrast}: outside it the local equations, partition of unity "
                "and Galerkin checks are not shown to see their breaks"
            )

    @property
    def fine_cells(self) -> int:
        """The number of fine squares along a side of the unit square, ``M``."""
        return self.coarse_cells * self.refinement

    @property
    def arm_cells(self) -> float:
        """The width of an arm of a snowflake, in fine cells."""
        return (
            SnowflakeField.arm_width(self.diameter / self.coarse_cells)
            * self.fine_cells
        )


def main(params: Parameters) -> None:
    """
    Solve with the multiscale method, check the solve, and draw the figure.

    The checks run in this order: the local equations of the basis functions, the
    partition of unity, the Galerkin equations of the solution, and the conditions
    the solver imposes. A failure of any stops the run before any file is written.

    :param params: The parameters of the run.
    :raises RuntimeError: If a check fails or cannot run.
    :raises ValueError: If the DOLFINx copy of the fine mesh, which the checks use, is
        not the fine mesh of the run.
    """
    logger.info("running with %s", params)

    mesh = MultiscaleMesh(
        coarse_cells=params.coarse_cells, refinement=params.refinement
    )
    field = SnowflakeField(
        inclusions=SnowflakeField.place(
            coarse_cells=params.coarse_cells,
            count=params.inclusions,
            diameter=params.diameter,
            seed=params.seed,
        ),
        contrast=params.contrast,
    )
    source = LampSource()
    problem = FineProblem(mesh=mesh, coefficient=field.values(mesh.centroids))
    result = MsfemSolver(problem=problem).solve(source=source.values(mesh.coordinates))

    system = DolfinxSystem.assemble(mesh=mesh, field=field)
    local = LocalEquationsCheck().verify(system=system, basis=result.basis, mesh=mesh)
    logger.info(
        "local equations check passed: residual %.3e of %.3e allowed, at worst at "
        "coarse vertex %d",
        local.measured,
        local.allowed,
        local.vertex,
    )
    partition = PartitionOfUnityCheck().verify(
        system=system, basis=result.basis, mesh=mesh
    )
    logger.info(
        "partition of unity check passed: error %.3e of %.3e allowed",
        partition.measured,
        partition.allowed,
    )
    galerkin = GalerkinCheck().verify(
        system=system, mesh=mesh, source=source, result=result
    )
    logger.info(
        "Galerkin check passed: residual %.3e of %.3e allowed, for a load of norm %.3e",
        galerkin.measured,
        galerkin.allowed,
        galerkin.load,
    )
    imposed = ImposedConditionsCheck().verify(mesh=mesh, result=result)
    logger.info(
        "imposed conditions check passed: boundary value %.3e of %.3e allowed, "
        "hat functions %.3e of %.3e allowed",
        imposed.boundary,
        imposed.boundary_allowed,
        imposed.hats,
        imposed.hats_allowed,
    )

    reference = problem.solve(source.values(mesh.coordinates))
    error = problem.energy_norm(result.solution - reference) / problem.energy_norm(
        reference
    )
    logger.info("relative energy error of the multiscale solution: %.4f", error)

    Style.use()
    figure = MultiscaleFigure(
        mesh=mesh,
        field=field,
        coefficient=problem.coefficient,
        basis=result.basis,
        solution=result.solution,
        error=error,
    ).draw()
    exporter = ImageExporter(output_dir=params.output_dir)
    exporter.png(figure, name="figure.png")
    exporter.preview(source="figure.png", name="preview.png")


if __name__ == "__main__":
    main(tyro.cli(Parameters))
