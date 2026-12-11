"""Drape a snow blanket over presents and a small tree and draw where it rests."""

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import numpy as np
import tyro
from mpi4py import MPI

from advent.export.image_exporter import ImageExporter
from advent.style.style import Style
from blanket_check import BlanketCheck
from blanket_figure import BlanketFigure
from blanket_solver import BlanketSolver
from obstacle import Obstacle

logger = logging.getLogger(__name__)
"""The logger of this script."""


@dataclass(frozen=True, slots=True, kw_only=True)
class Parameters:
    """The parameters of one run of this script."""

    MIN_SIZE: ClassVar[float] = 0.01
    """The smallest mesh size: a finer mesh costs far more than the picture needs."""

    MAX_SIZE: ClassVar[float] = Obstacle.MIN_FEATURE / 5.0
    """
    The largest mesh size: the smallest gap of the layout is five cells wide.

    Five is a heuristic: enough cells to resolve a gap between two objects.
    """

    SMOOTHING_CELLS: ClassVar[float] = 2.0
    """The width of the sides of a present, in cells: steep, and a few cells wide."""

    output_dir: Path = Path(__file__).resolve().parent / "output"
    """The folder the figure and its preview are written to."""

    size: float = 0.02
    """The target edge length of the mesh; the floor is 2 wide and 1.5 deep."""

    rim_height: float = 0.9
    """The height ``H`` of the blanket on the rim, above the tallest object."""

    load: float = 10.0
    """The weight ``c`` of the snow per area, so that ``f = -c``."""

    def __post_init__(self) -> None:
        """
        Refuse a mesh, a rim or a load that the picture cannot use.

        :raises ValueError: If ``size`` is outside the range from ``MIN_SIZE`` to
            ``MAX_SIZE``, if ``rim_height`` is not above the tallest object, or if
            the proved lower bound ``Obstacle.sag`` on the sag of the free blanket
            at the middle does not exceed ``rim_height``, so that the blanket would not
            be sure to sag below the floor without the obstacle.
        """
        if not self.MIN_SIZE <= self.size <= self.MAX_SIZE:
            raise ValueError(
                f"size must be in [{self.MIN_SIZE}, {self.MAX_SIZE}], got {self.size}"
            )
        tallest = Obstacle.tallest()
        if not (math.isfinite(self.rim_height) and self.rim_height > tallest):
            raise ValueError(
                "rim_height must be finite and above the tallest object "
                f"{tallest}, got {self.rim_height}"
            )
        if not (math.isfinite(self.load) and Obstacle.sag(self.load) > self.rim_height):
            raise ValueError(
                "load must be finite, with the lower bound on the sag of the free "
                f"blanket above rim_height: need {Obstacle.sag(self.load)} > "
                f"{self.rim_height}"
            )


def main(params: Parameters) -> None:
    """
    Solve the obstacle problem of the blanket and save its figure.

    The checks of ``BlanketCheck`` run on the solution, and the figure is written only
    if all pass.

    :param params: The parameters of the run.
    :raises RuntimeError: If the solve does not converge, or if a check fails, or has
        nothing to test.
    :raises ValueError: If the layout of ``Obstacle`` is broken, or a record of the
        solve or the checks is inconsistent.
    """
    logger.info("running with %s", params)

    mesh = Obstacle.floor().mesh(size=params.size).to_dolfinx(MPI.COMM_WORLD)
    solver = BlanketSolver.on(mesh, rim_height=params.rim_height, load=params.load)
    points = solver.space.tabulate_dof_coordinates()[:, :2].T
    obstacle = Obstacle(smoothing=Parameters.SMOOTHING_CELLS * params.size).height(
        np.ascontiguousarray(points)
    )
    solution = solver.solve(obstacle)
    logger.info("the obstacle solve took %d Newton steps", solution.iterations)

    result = BlanketCheck(
        space=solver.space,
        solution=solution.function,
        obstacle=obstacle,
        rim_height=params.rim_height,
        load=params.load,
    ).run()
    logger.info(
        "feasibility, rim and sign checks passed: shortfall %.3e and rim error %.3e "
        "(both of %.3e allowed), pull %.3e of %.3e allowed",
        result.shortfall,
        result.rim_error,
        result.allowed_length,
        result.pull,
        result.allowed_load,
    )
    logger.info(
        "scale check passed: imbalance %.3e of %.3e allowed, %d contact nodes",
        result.imbalance,
        result.allowed_load,
        int(result.contact.sum()),
    )

    Style.use()
    figure = BlanketFigure(
        points=points,
        triangles=solver.space.dofmap.list,
        obstacle=obstacle,
        blanket=solution.function.x.array,
        contact=result.contact,
    ).draw()
    exporter = ImageExporter(output_dir=params.output_dir)
    exporter.png(figure, name="figure.png")
    exporter.preview(source="figure.png", name="preview.png")


if __name__ == "__main__":
    main(tyro.cli(Parameters))
