"""Localised orthogonal decomposition for a Poisson problem with snow crystals."""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import tyro

from advent.export.image_exporter import ImageExporter
from advent.style.style import Style
from bump_source import BumpSource
from conditions_check import ConditionsCheck
from corrector_check import CorrectorCheck
from fine_solver import FineSolver
from lod_solver import LodSolver
from petrov_galerkin_check import PetrovGalerkinCheck
from snow_coefficient import SnowCoefficient
from snow_figure import SnowFigure

logger = logging.getLogger(__name__)
"""The logger of this script."""


@dataclass(frozen=True, slots=True, kw_only=True)
class Parameters:
    """The parameters of one run of this script."""

    MIN_COARSE_CELLS: ClassVar[int] = 4
    """The fewest coarse cells along a side: the figure draws four interior nodes."""

    MAX_COARSE_CELLS: ClassVar[int] = 10
    """
    The most coarse cells along a side; a heuristic that bounds the run time.

    ``MAX_FINE_CELLS`` and ``MIN_ARM_CELLS`` alone would allow 11, with the 29 fine
    cells per coarse cell that an arm of two cells needs.
    """

    MAX_FINE_CELLS: ClassVar[int] = 320
    """
    The most fine cells along a side; a heuristic.

    A patch of ``k`` layers has up to ``2k + 1`` coarse cells along a side, and gridlod
    factorises a matrix of that many fine nodes squared for each of the coarse cells.
    """

    MIN_LAYERS: ClassVar[int] = 1
    """The fewest layers of a patch, from the Specification of the day."""

    MAX_LAYERS: ClassVar[int] = 4
    """The most layers of a patch, from the Specification of the day."""

    MIN_CONTRAST: ClassVar[float] = 10.0
    """The smallest contrast, from the Specification of the day."""

    MAX_CONTRAST: ClassVar[float] = 1000.0
    """The largest contrast, from the Specification of the day."""

    MIN_ARM_CELLS: ClassVar[float] = 2.0
    """
    The fewest fine cells across an arm of a crystal.

    A choice: thinner arms are one or two staircase steps of the fine grid, and the
    crystal no longer shows in the solution.
    """

    ALLOWED_CEILING: ClassVar[float] = 1.0e-4
    """
    The largest value that a check may allow itself, relative to what it guards.

    The Specification of the day: a tenth of the 1e-3 scale break, so that each check
    sees its break. A check refuses to run if its allowed value is not below it.
    """

    ERROR_LAYERS: ClassVar[tuple[int, ...]] = (1, 2, 3)
    """The numbers of layers whose energy error the figure prints."""

    output_dir: Path = Path(__file__).resolve().parent / "output"
    """The folder the figure and its preview are written to."""

    coarse_cells: int = 8
    """The number of coarse cells along a side of the square, ``N_H``."""

    fine_per_coarse: int = 32
    """The number of fine cells along a side of a coarse cell, ``n_f``."""

    layers: int = 2
    """The number of layers of coarse cells in a patch, ``k``, for the picture."""

    contrast: float = 100.0
    """The ratio ``β`` over alpha of the crystals to the background."""

    crystals: int = 20
    """The number of crystals."""

    seed: int = 19
    """The seed of the scatter of the crystals and of the random functions of checks."""

    def __post_init__(self) -> None:
        """
        Refuse grids, layers, a contrast or crystals that a check or the run cannot use.

        :raises ValueError: If ``coarse_cells`` is outside ``MIN_COARSE_CELLS`` to
            ``MAX_COARSE_CELLS``, ``fine_per_coarse`` gives an arm narrower than
            ``MIN_ARM_CELLS`` or ``coarse_cells * fine_per_coarse`` is above
            ``MAX_FINE_CELLS``, ``layers`` is outside ``MIN_LAYERS`` to ``MAX_LAYERS``,
            ``contrast`` is outside ``MIN_CONTRAST`` to ``MAX_CONTRAST``,
            ``crystals`` is below 1 or above what the grid holds, or ``seed`` is
            negative.
        """
        if self.seed < 0:
            raise ValueError(f"seed must not be negative, got {self.seed}")
        if not self.MIN_COARSE_CELLS <= self.coarse_cells <= self.MAX_COARSE_CELLS:
            raise ValueError(
                f"coarse_cells must be in [{self.MIN_COARSE_CELLS}, "
                f"{self.MAX_COARSE_CELLS}], got {self.coarse_cells}"
            )
        arm = SnowCoefficient.arm_cells(fine_per_coarse=self.fine_per_coarse)
        if not arm >= self.MIN_ARM_CELLS:
            raise ValueError(
                f"fine_per_coarse {self.fine_per_coarse} gives an arm {arm:.2f} fine "
                f"cells wide, below {self.MIN_ARM_CELLS}: the crystals would not show "
                "in the solution"
            )
        if self.coarse_cells * self.fine_per_coarse > self.MAX_FINE_CELLS:
            raise ValueError(
                "coarse_cells * fine_per_coarse must be at most "
                f"{self.MAX_FINE_CELLS}, got {self.coarse_cells * self.fine_per_coarse}"
                ": beyond it the run is slow and the allowed value of the partition "
                f"check, which grows with its square, is not shown to stay below "
                f"{self.ALLOWED_CEILING:g}"
            )
        if not self.MIN_LAYERS <= self.layers <= self.MAX_LAYERS:
            raise ValueError(
                f"layers must be in [{self.MIN_LAYERS}, {self.MAX_LAYERS}], "
                f"got {self.layers}"
            )
        if not self.MIN_CONTRAST <= self.contrast <= self.MAX_CONTRAST:
            raise ValueError(
                f"contrast must be in [{self.MIN_CONTRAST}, {self.MAX_CONTRAST}], "
                f"got {self.contrast}: outside it the allowed value of the partition "
                "check, which grows with the contrast, is not shown to stay below "
                f"{self.ALLOWED_CEILING:g}, nor the crystals to show in the solution"
            )
        room = SnowCoefficient.capacity(coarse_cells=self.coarse_cells)
        if not 1 <= self.crystals <= room:
            raise ValueError(
                f"crystals must be in [1, {room}] for {self.coarse_cells} coarse "
                f"cells, got {self.crystals}: more do not fit apart"
            )

    @property
    def fine_cells(self) -> int:
        """The number of fine cells along a side of the square."""
        return self.coarse_cells * self.fine_per_coarse

    @property
    def error_layers(self) -> tuple[int, ...]:
        """The numbers of layers that are solved: the table's and the picture's."""
        return tuple(sorted({*self.ERROR_LAYERS, self.layers}))


def main(params: Parameters) -> None:
    """
    Solve with the LOD for several numbers of layers, check each, and draw the result.

    For each number of layers the exactness check of the correctors runs first, then
    the Petrov-Galerkin check, then the checks of the imposed conditions. A failure of
    any stops the run before any file is written.

    :param params: The parameters of the run.
    :raises RuntimeError: If a check fails or cannot run.
    """
    logger.info("running with %s", params)

    coefficient = SnowCoefficient(
        coarse_cells=params.coarse_cells,
        fine_per_coarse=params.fine_per_coarse,
        contrast=params.contrast,
        crystals=params.crystals,
        seed=params.seed,
    ).values()
    source = BumpSource().nodal(cells=params.fine_cells)

    solutions: dict[int, LodSolver.Solution] = {}
    for layers in params.error_layers:
        solution = LodSolver(
            coarse_cells=params.coarse_cells,
            fine_per_coarse=params.fine_per_coarse,
            layers=layers,
        ).solve(coefficient=coefficient, source=source)

        correctors = CorrectorCheck(
            coarse_cells=params.coarse_cells,
            fine_per_coarse=params.fine_per_coarse,
            layers=layers,
            coefficient=coefficient,
            seed=params.seed,
            ceiling=Parameters.ALLOWED_CEILING,
        ).verify(solution)
        logger.info(
            "corrector check passed for k=%d: difference %.3e of %.3e allowed",
            layers,
            correctors.error,
            correctors.allowed,
        )
        galerkin = PetrovGalerkinCheck(
            coarse_cells=params.coarse_cells,
            fine_per_coarse=params.fine_per_coarse,
            coefficient=coefficient,
            source=source,
            ceiling=Parameters.ALLOWED_CEILING,
        ).verify(solution)
        logger.info(
            "Petrov-Galerkin check passed for k=%d: residual %.3e of %.3e allowed",
            layers,
            galerkin.residual,
            galerkin.allowed,
        )
        conditions = ConditionsCheck(
            coarse_cells=params.coarse_cells,
            fine_per_coarse=params.fine_per_coarse,
            layers=layers,
            coefficient=coefficient,
            ceiling=Parameters.ALLOWED_CEILING,
        ).verify(solution)
        logger.info(
            "condition checks passed for k=%d: boundary %.3e of %.3e allowed, "
            "partition of unity %.3e of %.3e allowed",
            layers,
            conditions.boundary,
            conditions.boundary_allowed,
            conditions.partition,
            conditions.partition_allowed,
        )
        solutions[layers] = solution

    reference = FineSolver(
        coarse_cells=params.coarse_cells, fine_per_coarse=params.fine_per_coarse
    ).solve(coefficient=coefficient, source=source)
    errors = {
        layers: reference.relative_energy_error(solution.values)
        for layers, solution in solutions.items()
    }
    for layers, error in errors.items():
        logger.info("relative energy error for k=%d: %.4f", layers, error)

    shown = solutions[params.layers]
    Style.use()
    figure = SnowFigure(
        coarse_cells=params.coarse_cells,
        layers=params.layers,
        coefficient=coefficient,
        basis=shown.basis,
        solution=shown.values,
        errors=errors,
    ).draw()
    exporter = ImageExporter(output_dir=params.output_dir)
    exporter.png(figure, name="figure.png")
    exporter.preview(source="figure.png", name="preview.png")


if __name__ == "__main__":
    main(tyro.cli(Parameters))
