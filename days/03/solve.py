"""Solve a Poisson problem with vertex-centred finite volumes and paint it as glass."""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import numpy as np
import tyro
from matplotlib.colors import LogNorm, Normalize

from advent.export.image_exporter import ImageExporter
from advent.style.colormap import Colormap
from advent.style.figure_size import FigureSize
from advent.style.style import Style
from arched_window import ArchedWindow
from dual_mesh import DualMesh
from finite_volume_system import FiniteVolumeSystem
from panes import Panes
from rose_window import RoseWindow
from sanity_check import SanityCheck
from stained_glass import StainedGlass

logger = logging.getLogger(__name__)
"""The logger of this script."""


@dataclass(frozen=True, slots=True, kw_only=True)
class Parameters:
    """The parameters of one run of this script."""

    CONDUCTIVITIES: ClassVar[tuple[float, ...]] = (0.01, 0.1, 1.0)
    """
    The low, middle and high conductivity of the glass of ``RoseWindow``.

    A contrast of 100 over shapes many panes wide shows in the solution: glass that
    conducts badly traps the heat it makes and glows. A choice for the picture.
    """

    MIN_SIZE: ClassVar[float] = 0.01
    """The smallest mesh size: a finer mesh has far too many panes for a window."""

    MAX_SIZE: ClassVar[float] = 0.25
    """The largest mesh size, a quarter of the window height: coarser has few panes."""

    output_dir: Path = Path(__file__).resolve().parent / "output"
    """The folder the figure and its preview are written to."""

    size: float = 0.04
    """The target edge length of the mesh, with the height of the window 1."""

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
    Solve ``-div(k grad u) = 1`` in an arched window and paint it as stained glass.

    :param params: The parameters of the run.
    """
    logger.info("running with %s", params)

    window = ArchedWindow.from_mesh_size(params.size).build()
    mesh = window.mesh(size=params.size)
    dual = DualMesh.from_mesh(mesh)
    panes = Panes.from_mesh(mesh, region=window)

    low, middle, high = Parameters.CONDUCTIVITIES
    design = RoseWindow(low=low, middle=middle, high=high)
    conductivity = design.conductivity(dual.mesh.points)
    system = FiniteVolumeSystem.assemble(
        dual=dual,
        conductivity=conductivity,
        load=panes.areas,
        dirichlet=np.zeros(panes.areas.size),
    )
    solution = system.solve()

    SanityCheck(dual=dual, panes=panes, area=window.polygon.area).run()

    Style.use()
    figure = Style.figure(FigureSize.WIDE)
    figure.set_layout_engine(
        "constrained", h_pad=StainedGlass.EDGE_PAD, w_pad=StainedGlass.EDGE_PAD
    )
    left, right = figure.subplots(1, 2)
    glass = StainedGlass(panes=panes)
    conductivity_glass = glass.paint(
        left,
        values=conductivity,
        colormap=Colormap.COLD.colormap,
        norm=LogNorm(min(Parameters.CONDUCTIVITIES), max(Parameters.CONDUCTIVITIES)),
    )
    left.set_title(r"conductivity $\kappa$")
    colourbar = figure.colorbar(
        conductivity_glass,
        ax=left,
        shrink=0.7,
        ticks=list(Parameters.CONDUCTIVITIES),
        format="%g",
    )
    colourbar.minorticks_off()
    solution_glass = glass.paint(
        right,
        values=solution,
        colormap=Colormap.WARM.colormap,
        norm=Normalize(0.0, solution.max()),
    )
    right.set_title(r"solution $u$")
    figure.colorbar(solution_glass, ax=right, shrink=0.7)

    exporter = ImageExporter(output_dir=params.output_dir)
    exporter.png(figure, name="figure.png")
    exporter.preview(source="figure.png", name="preview.png")


if __name__ == "__main__":
    main(tyro.cli(Parameters))
