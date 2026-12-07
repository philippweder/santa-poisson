"""Mixed finite elements: heat flux carried away from a candle flame."""

import logging
import math
from dataclasses import dataclass
from pathlib import Path

import tyro

from advent.export.image_exporter import ImageExporter
from candle_domain import CandleDomain
from flux_check import FluxCheck
from flux_figure import FluxFigure
from flux_solution import FluxSolution

logger = logging.getLogger(__name__)
"""The logger of this script."""


@dataclass(frozen=True, slots=True, kw_only=True)
class Parameters:
    """The parameters of one run of this script."""

    output_dir: Path = Path(__file__).resolve().parent / "output"
    """The folder the figure and its preview are written to."""
    mesh_size: float = 0.01
    """The target of the largest edge length of the mesh; the candle is 1 high."""
    arrow_spacing: float = 0.06
    """The distance between neighbouring flux arrows, in the units of the candle."""

    def __post_init__(self) -> None:
        """
        Refuse sizes that do not make a mesh and a picture.

        :raises ValueError: If ``mesh_size`` or ``arrow_spacing`` is not finite and
            positive, or ``arrow_spacing`` is below ``mesh_size``, a heuristic: the
            squares of the arrow lattice then often hold no cell midpoint.
        """
        for name, value in (
            ("mesh_size", self.mesh_size),
            ("arrow_spacing", self.arrow_spacing),
        ):
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(f"{name} must be finite and positive, got {value}")
        if self.arrow_spacing < self.mesh_size:
            raise ValueError(
                f"arrow_spacing {self.arrow_spacing} must not be below mesh_size "
                f"{self.mesh_size}"
            )


def main(params: Parameters) -> None:
    """
    Solve the mixed Poisson problem on the candle, check it and draw it.

    The figure is written only after the checks pass.

    :param params: The parameters of the run.
    """
    logger.info("running with %s", params)

    domain = CandleDomain.build(mesh_size=params.mesh_size)
    solution = FluxSolution.solve(domain)
    FluxCheck(solution=solution).verify()

    figure = FluxFigure(solution=solution, arrow_spacing=params.arrow_spacing).draw()
    exporter = ImageExporter(output_dir=params.output_dir)
    exporter.png(figure, name="figure.png")
    exporter.preview(source="figure.png", name="preview.png")


if __name__ == "__main__":
    main(tyro.cli(Parameters))
