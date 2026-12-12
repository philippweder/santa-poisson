"""Find the charge on a Christmas tree at a fixed potential, by boundary elements."""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import tyro

from advent.export.scene_exporter import SceneExporter
from capacitance_check import CapacitanceCheck
from charge_scene import ChargeScene
from charge_solver import ChargeSolver
from geometry_check import GeometryCheck
from tree_solid import TreeSolid

logger = logging.getLogger(__name__)
"""The logger of this script."""


@dataclass(frozen=True, slots=True, kw_only=True)
class Parameters:
    """The parameters of one run of this script."""

    MIN_SIZE: ClassVar[float] = 0.02
    """
    The smallest mesh size, a heuristic: the dense matrix holds one number per pair of
    triangles, so its memory grows as the fourth power of the inverse size.
    """

    MAX_SIZE: ClassVar[float] = 0.2
    """The largest mesh size, a fifth of the height; a heuristic, chosen by eye."""

    output_dir: Path = Path(__file__).resolve().parent / "output"
    """The folder the scene and its preview are written to."""

    size: float = 0.03
    """The target edge length of the surface mesh, with the height of the tree 1."""

    def __post_init__(self) -> None:
        """
        Refuse a mesh size outside the supported range.

        :raises ValueError: If ``size`` is not in the range from ``MIN_SIZE`` to
            ``MAX_SIZE``.
        """
        if not self.MIN_SIZE <= self.size <= self.MAX_SIZE:
            raise ValueError(
                f"size must be in [{self.MIN_SIZE}, {self.MAX_SIZE}], got {self.size}"
            )


def main(params: Parameters) -> None:
    """
    Solve for the charge on a tree at potential 1 and save the scene.

    The geometry check and the capacitance check run before any file is written, and
    a failure of either stops the run.

    :param params: The parameters of the run.
    :raises RuntimeError: If the check of the geometry or of the capacitance fails,
        or GMRES does not converge.
    """
    logger.info("running with %s", params)

    built = TreeSolid().mesh(size=params.size)
    geometry = GeometryCheck(
        surface=built.surface, volume=built.volume, size=params.size
    ).run()
    logger.info(
        "geometry check passed: Euler characteristic %d, volume difference %.3e of "
        "%.3e allowed",
        geometry.euler_characteristic,
        geometry.volume_difference,
        geometry.allowed,
    )

    capacitance = CapacitanceCheck().run()
    logger.info(
        "capacitance check passed: fitted exponent %.2f, extrapolated charge %.6f, "
        "error %.3e of %.3e allowed",
        capacitance.order,
        capacitance.extrapolated,
        capacitance.error,
        capacitance.allowed,
    )

    solution = ChargeSolver.on_surface(built.surface).solve()
    logger.info(
        "tree: %d triangles, charge %.6f (%.3f of the sphere), %d GMRES steps",
        solution.density.size,
        solution.charge,
        solution.charge / CapacitanceCheck.EXACT_CAPACITANCE,
        solution.iterations,
    )

    plotter = ChargeScene(surface=built.surface, density=solution.density).plotter()
    exporter = SceneExporter(output_dir=params.output_dir)
    try:
        exporter.screenshot(plotter, name="preview.png")
        exporter.scene(plotter, name="scene.html")
    finally:
        plotter.close()


if __name__ == "__main__":
    main(tyro.cli(Parameters))
