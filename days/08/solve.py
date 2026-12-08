"""Solve a Poisson problem on a striped candy cane with discontinuous Galerkin."""

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import dolfinx.fem
import dolfinx.mesh
import numpy as np
import tyro
from mpi4py import MPI

from advent.export.image_exporter import ImageExporter
from advent.shapes.candy_cane import CandyCane
from advent.style.style import Style
from candy_stripes import CandyStripes
from exactness_check import ExactnessCheck
from scale_check import ScaleCheck
from sipg_solver import SipgSolver
from striped_figure import StripedFigure
from weights_check import WeightsCheck

logger = logging.getLogger(__name__)
"""The logger of this script."""


@dataclass(frozen=True, slots=True, kw_only=True)
class Parameters:
    """The parameters of one run of this script."""

    MIN_CELLS_PER_STRIPE: ClassVar[int] = 4
    """The smallest ratio of the width of a stripe to the target edge length."""

    CANE_THICKNESS: ClassVar[float] = 0.125
    """
    The thickness of the cane, in the units of ``stripe_width``.

    ``CandyCane`` is 0.2 thick for a stick of length 1, and the whole cane, 1.6 high
    before ``Shape.normalised``, is scaled to a larger side of 1: about 0.2 / 1.6.
    """

    MAX_STRIPE_FRACTION: ClassVar[float] = 0.3
    """
    The largest ratio of ``stripe_width`` to ``CANE_THICKNESS``; a heuristic.

    Checked, not derived: see ``WeightsCheck`` for the swept pairs and what was not run.
    """

    WHITE_KAPPA: ClassVar[float] = 1.0
    """The coefficient on the white stripes."""

    RED_KAPPA: ClassVar[float] = 0.01
    """
    The coefficient on the red stripes.

    A contrast of 100 over stripes several cells wide: the red stripes conduct badly,
    and the solution shows it. A choice for the picture.
    """

    output_dir: Path = Path(__file__).resolve().parent / "output"
    """The folder the figure and its preview are written to."""

    size: float = 0.005
    """The target edge length of the mesh, with the larger side of the cane 1."""

    stripe_width: float = 0.03
    """
    The width of a stripe, across it, with the larger side of the cane 1.

    About a quarter of the thickness of the cane, ``CANE_THICKNESS``; at most
    ``MAX_STRIPE_FRACTION`` of it.
    """

    def __post_init__(self) -> None:
        """
        Refuse a mesh that does not resolve the stripes, and stripes too wide to check.

        :raises ValueError: If ``size`` or ``stripe_width`` is not finite and positive,
            the stripe is narrower than ``MIN_CELLS_PER_STRIPE`` target edge lengths,
            or it is wider than ``MAX_STRIPE_FRACTION`` of the thickness of the cane.
        """
        for name, value in (("size", self.size), ("stripe_width", self.stripe_width)):
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(f"{name} must be finite and positive, got {value}")
        if self.stripe_width < self.MIN_CELLS_PER_STRIPE * self.size:
            raise ValueError(
                f"stripe_width {self.stripe_width} must be at least "
                f"{self.MIN_CELLS_PER_STRIPE} times size {self.size}"
            )
        widest = self.MAX_STRIPE_FRACTION * self.CANE_THICKNESS
        if self.stripe_width > widest:
            raise ValueError(
                f"stripe_width {self.stripe_width} must be at most {widest}, "
                f"{self.MAX_STRIPE_FRACTION} of the thickness of the cane: wider "
                "stripes can hide swapped weights from the weights check"
            )


def main(params: Parameters) -> None:
    """
    Solve ``-∇·(κ∇u) = 1`` on a candy cane with stripes of ``κ``, and draw it.

    ``κ`` is 1 on the white stripes and 0.01 on the red ones, and ``u = 0`` on the
    boundary. The three checks run before any file is written.

    :param params: The parameters of the run.
    :raises RuntimeError: If the exactness, scale or weights check fails.
    """
    logger.info("running with %s", params)

    cane = CandyCane().build()
    mesh = cane.mesh(size=params.size).to_dolfinx(MPI.COMM_WORLD)
    cells = np.arange(mesh.topology.index_map(mesh.topology.dim).size_local)
    midpoints = dolfinx.mesh.compute_midpoints(mesh, mesh.topology.dim, cells)

    stripes = CandyStripes(
        width=params.stripe_width,
        white=Parameters.WHITE_KAPPA,
        red=Parameters.RED_KAPPA,
    )
    kappa = dolfinx.fem.Function(dolfinx.fem.functionspace(mesh, ("DG", 0)))
    kappa.x.array[kappa.function_space.dofmap.list[:, 0]] = stripes.kappa(midpoints.T)

    exactness = ExactnessCheck(mesh=mesh).verify()
    logger.info(
        "exactness check passed: error %.3e of %.3e allowed",
        exactness.error,
        exactness.allowed,
    )

    source = dolfinx.fem.Constant(mesh, dolfinx.default_scalar_type(1.0))
    solver = SipgSolver.on(kappa)
    solution = solver.solve(
        source=source,
        boundary_value=dolfinx.fem.Constant(mesh, dolfinx.default_scalar_type(0.0)),
    )

    scale = ScaleCheck(solver=solver).verify(source=source, solution=solution)
    logger.info(
        "scale check passed: boundary integral %.6e, source integral %.6e, "
        "%.3e allowed",
        scale.flux,
        scale.heat,
        scale.allowed,
    )
    weights = WeightsCheck(solver=solver).verify(source=source, solution=solution)
    logger.info(
        "weights check passed: SIPG peak %.6e, continuous peak %.6e, %.3e allowed",
        weights.sipg_peak,
        weights.continuous_peak,
        weights.allowed,
    )

    Style.use()
    figure = StripedFigure(
        kappa=kappa, solution=solution.function, outline=cane.polygon
    ).figure()
    exporter = ImageExporter(output_dir=params.output_dir)
    exporter.png(figure, name="figure.png")
    exporter.preview(source="figure.png", name="preview.png")


if __name__ == "__main__":
    main(tyro.cli(Parameters))
