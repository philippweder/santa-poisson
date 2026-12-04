"""Solve the Poisson problem with heat sources at the buttons of a snowman."""

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import numpy as np
import tyro
import ufl
from mpi4py import MPI

from advent.export.scene_exporter import SceneExporter
from advent.shapes.snowman import Snowman
from button_source import ButtonSource
from dirichlet_solver import DirichletSolver
from patch_test import PatchTest
from warped_scene import WarpedScene

logger = logging.getLogger(__name__)
"""The logger of this script."""


@dataclass(frozen=True, slots=True, kw_only=True)
# housestyle: ignore[dataclass-unvalidated] any folder is legal; the exporter makes it
class Parameters:
    """The parameters of one run of this script."""

    MIN_CELLS_PER_WIDTH: ClassVar[int] = 3
    """The smallest ratio of the width of a bump to the target edge length."""

    output_dir: Path = Path(__file__).resolve().parent / "output"
    """The folder the scene and its preview are written to."""

    width_fraction: float = 0.012
    """The standard deviation of each Gaussian bump, in heights of the snowman."""

    cells_per_width: int = 3
    """The width of a bump over the target edge length; at least the minimum above."""

    def __post_init__(self) -> None:
        """
        Refuse a width or a target edge length that the picture cannot use.

        :raises ValueError: If ``width_fraction`` is not finite and positive, or
            ``cells_per_width`` is below ``MIN_CELLS_PER_WIDTH``.
        """
        if not (math.isfinite(self.width_fraction) and self.width_fraction > 0.0):
            raise ValueError(
                f"width_fraction must be finite and positive, got {self.width_fraction}"
            )
        if self.cells_per_width < self.MIN_CELLS_PER_WIDTH:
            raise ValueError(
                f"cells_per_width must be at least {self.MIN_CELLS_PER_WIDTH}, "
                f"got {self.cells_per_width}"
            )


def main(params: Parameters) -> None:
    """
    Solve ``-Δu = f`` on a snowman and save the solution as a warped surface.

    The patch test and the weak form check run first, and a failure of either stops the
    run before any file is written.

    :param params: The parameters of the run.
    :raises RuntimeError: If the patch test finds a larger error than rounding explains,
        or cannot bound that error, or if the weak form check finds a larger residual
        than rounding explains.
    """
    logger.info("running with %s", params)

    snowman = Snowman()
    shape = snowman.build()
    _, min_y, _, max_y = shape.bounds
    width = params.width_fraction * (max_y - min_y)
    mesh = shape.mesh(size=width / params.cells_per_width).to_dolfinx(MPI.COMM_WORLD)
    solver = DirichletSolver.on(mesh)

    patch_test = PatchTest(solver=solver)
    patch = patch_test.run()
    # Written as a negation, so that a NaN error fails the check.
    if not patch.error <= patch.allowed:
        raise RuntimeError(
            f"patch test failed: the largest nodal error is {patch.error:.3e}, "
            f"the allowed error is {patch.allowed:.3e}"
        )
    logger.info(
        "patch test passed: error %.3e of %.3e allowed", patch.error, patch.allowed
    )

    weak_form = patch_test.weak_form_residual()
    # Written as a negation, so that a NaN residual fails the check.
    if not weak_form.residual <= weak_form.allowed:
        raise RuntimeError(
            "weak form check failed: the largest residual is "
            f"{weak_form.residual:.3e}, the allowed residual is {weak_form.allowed:.3e}"
        )
    logger.info(
        "weak form check passed: residual %.3e of %.3e allowed",
        weak_form.residual,
        weak_form.allowed,
    )

    buttons = ButtonSource.on_snowman(snowman, shape, width=width)
    solution = solver.solve(
        source=buttons.expression(ufl.SpatialCoordinate(mesh)),
        boundary_value=lambda x: np.zeros(x.shape[1]),
    )

    plotter = WarpedScene(
        function=solution.function, buttons=buttons.positions
    ).plotter()
    exporter = SceneExporter(output_dir=params.output_dir)
    try:
        exporter.screenshot(plotter, name="preview.png")
        exporter.scene(plotter, name="scene.html")
    finally:
        plotter.close()


if __name__ == "__main__":
    main(tyro.cli(Parameters))
