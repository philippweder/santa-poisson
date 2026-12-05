"""Solve the Laplace equation on a snow globe of a few curved elements of degree 5."""

import logging
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tyro
from numpy.typing import NDArray

from advent.export.image_exporter import ImageExporter
from advent.style.style import Style
from globe_figure import GlobeFigure
from globe_mesh import GlobeMesh
from harmonic_solution import HarmonicSolution
from reproduction_check import ReproductionCheck

logger = logging.getLogger(__name__)
"""The logger of this script."""


@dataclass(frozen=True, slots=True, kw_only=True)
class Parameters:
    """The parameters of one run of this script."""

    output_dir: Path = Path(__file__).resolve().parent / "output"
    """The folder the figure and its preview are written to."""
    mesh_size: float = 0.8
    """The target edge length of the elements of the unit disc."""
    degree: int = 5
    """The degree of the Lagrange elements."""
    samples: int = 24
    """The number of sample intervals along each side of an element in the picture."""

    def __post_init__(self) -> None:
        """
        Refuse parameters the run cannot use.

        :raises ValueError: If ``mesh_size`` is not positive and finite, ``degree`` is
            below the degree of the polynomial of the sanity check, or ``samples`` is
            below 1.
        """
        if not (math.isfinite(self.mesh_size) and self.mesh_size > 0.0):
            raise ValueError(
                f"mesh_size must be positive and finite, got {self.mesh_size}"
            )
        if self.degree < ReproductionCheck.MIN_DEGREE:
            raise ValueError(
                f"degree must be at least {ReproductionCheck.MIN_DEGREE}, the degree of"
                f" the polynomial of the sanity check, got {self.degree}"
            )
        if self.samples < 1:
            raise ValueError(f"samples must be at least 1, got {self.samples}")


def sixfold(points: NDArray[np.float64]) -> NDArray[np.float64]:
    """
    Return the Dirichlet data ``cos(6 θ)`` of the globe.

    :param points: The points, of shape ``(3, n)``, the last row unused.
    :returns: The ``n`` values.
    """
    return np.cos(6.0 * np.arctan2(points[1], points[0]))


def main(params: Parameters) -> None:
    """
    Draw the solution of ``-Δu = 0`` on the unit disc with data ``cos(6 θ)``.

    The solver first runs on a straight hexagon, where degree-5 elements must
    reproduce a polynomial of degree 5, and then on the curved disc mesh of the
    picture, where they must reproduce a harmonic polynomial of degree 2. That is the
    highest degree the curved elements hold: the exact solution ``r^6 cos(6 θ)`` has
    degree 6 and is not in the degree-5 space, and on a curved element the space is
    that of degree-5 polynomials carried through the curved map, which holds the
    polynomials in ``x`` and ``y`` up to degree 2 and in general no higher ones. The
    area of that mesh is also compared with the area its boundary gives. No file is
    written if a check fails.

    :param params: The parameters of the run.
    :raises RuntimeError: If a sanity check finds a larger difference than rounding
        explains.
    """
    logger.info("running with %s", params)

    check = ReproductionCheck.run(degree=params.degree)
    logger.info("sanity check passed: %s", check)

    mesh = GlobeMesh(size=params.mesh_size).disc()
    curved = ReproductionCheck.run_curved(mesh=mesh, degree=params.degree)
    logger.info("curved sanity check passed: %s", curved)
    area = ReproductionCheck.run_area(mesh=mesh)
    logger.info("area check passed: %s", area)

    solution = HarmonicSolution.solve(
        mesh=mesh, degree=params.degree, boundary_data=sixfold
    )

    Style.use()
    figure = GlobeFigure(function=solution.function, samples=params.samples).draw()

    exporter = ImageExporter(output_dir=params.output_dir)
    exporter.png(figure, name="figure.png")
    exporter.preview(source="figure.png", name="preview.png")


if __name__ == "__main__":
    main(tyro.cli(Parameters))
