"""Adapt a mesh to three glowing garlands on a tree and draw what the mesh became."""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import tyro

from adaptive_loop import AdaptiveLoop
from advent.export.image_exporter import ImageExporter
from advent.shapes.tree_outline import TreeOutline
from advent.style.style import Style
from boundary_check import BoundaryCheck
from energy_check import EnergyCheck
from garland_figure import GarlandFigure
from garland_source import GarlandSource
from linear_system import LinearSystem
from patch_check import PatchCheck

logger = logging.getLogger(__name__)
"""The logger of this script."""


@dataclass(frozen=True, slots=True, kw_only=True)
class Parameters:
    """The parameters of one run of this script."""

    MIN_WIDTH: ClassVar[float] = 0.005
    """The thinnest garland: the first mesh could miss a much thinner one."""

    MAX_WIDTH: ClassVar[float] = 0.05
    """The widest garland: wider ones run into each other."""

    MIN_TOLERANCE: ClassVar[float] = 0.05
    """The smallest tolerance: below it the mesh is too fine to be seen in a picture."""

    MAX_TOLERANCE: ClassVar[float] = 0.25
    """The largest tolerance: above it the mesh is too coarse to follow a garland."""

    output_dir: Path = Path(__file__).resolve().parent / "output"
    """The folder the figure and its preview are written to."""

    width: float = 0.008
    """The half width of a garland; the tree is 1 high."""

    tolerance: float = 0.12
    """The wanted relative error in the energy norm, as estimated."""

    def __post_init__(self) -> None:
        """
        Refuse a garland or a tolerance that the picture cannot use.

        :raises ValueError: If ``width`` or ``tolerance`` is outside its range.
        """
        if not self.MIN_WIDTH <= self.width <= self.MAX_WIDTH:
            raise ValueError(
                f"width must be in [{self.MIN_WIDTH}, {self.MAX_WIDTH}], got "
                f"{self.width}"
            )
        if not self.MIN_TOLERANCE <= self.tolerance <= self.MAX_TOLERANCE:
            raise ValueError(
                f"tolerance must be in [{self.MIN_TOLERANCE}, {self.MAX_TOLERANCE}], "
                f"got {self.tolerance}"
            )


def main(params: Parameters) -> None:
    """
    Solve ``-Δu = f`` on the tree on a mesh that adapts itself, check it and draw it.

    The figure is written only after the checks pass.

    :param params: The parameters of the run.
    """
    logger.info("running with %s", params)

    shape = TreeOutline().build()
    source = GarlandSource(width=params.width)
    solution = AdaptiveLoop(
        shape=shape, source=source, tolerance=params.tolerance
    ).run()

    system = LinearSystem.assemble(points=solution.points, triangles=solution.triangles)
    error = PatchCheck(mesh=solution.mesh, system=system).verify()
    logger.info("the patch check passed, relative error %.3e", error)
    error = EnergyCheck(solution=solution, system=system, source=source).verify()
    logger.info("the energy check passed, relative difference %.3e", error)
    BoundaryCheck(solution=solution, system=system).verify()
    logger.info("the boundary check passed")

    Style.use()
    figure = GarlandFigure(solution=solution, source=source, shape=shape).draw()
    exporter = ImageExporter(output_dir=params.output_dir)
    exporter.png(figure, name="figure.png")
    exporter.preview(source="figure.png", name="preview.png")


if __name__ == "__main__":
    main(tyro.cli(Parameters))
