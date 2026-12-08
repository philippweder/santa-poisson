from dataclasses import dataclass
from typing import ClassVar

import dolfinx.fem
import numpy as np
import shapely
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.figure import Figure
from matplotlib.tri import Triangulation

from advent.style.colormap import Colormap
from advent.style.figure_size import FigureSize
from advent.style.palette import Palette
from advent.style.style import Style


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
# housestyle: ignore[dataclass-unvalidated] any pair of functions on one mesh is legal
class StripedFigure:
    """
    The two panels of the day: the stripes of ``κ`` and the SIPG solution beside them.

    Both panels are drawn cell by cell from the data that the solver used. The left
    panel colours each cell by its coefficient, red or white, and outlines the cane,
    which is white on a white page. The right panel draws each cell with its own linear
    piece of the discontinuous solution, so that jumps between cells show as they are.
    No facet is drawn. The few small negative values of the discrete solution take the
    lowest colour.
    """

    EDGE_PAD: ClassVar[float] = 0.25
    """
    The space to keep free at the edge of the figure, in inches.

    The preview of a ``FigureSize.WIDE`` figure crops 0.15 in at the top and at the
    bottom, so this is a little more, as on days 02 and 03.
    """

    kappa: dolfinx.fem.Function
    """The coefficient, piecewise constant on the cells."""

    solution: dolfinx.fem.Function
    """The discontinuous P1 solution on the mesh of ``kappa``."""

    outline: shapely.Polygon
    """The cane, whose outer boundary is drawn on the left panel."""

    def figure(self) -> Figure:
        """
        Draw the figure.

        :returns: The figure, with the stripes of ``κ`` on the left and the solution on
            the right, each with its own colour bar.
        """
        mesh = self.kappa.function_space.mesh
        coordinates = mesh.geometry.x
        cells = Triangulation(
            coordinates[:, 0], coordinates[:, 1], mesh.geometry.dofmap
        )
        values = self.kappa.x.array[self.kappa.function_space.dofmap.list[:, 0]]
        low, high = float(values.min()), float(values.max())
        red = values < high

        space = self.solution.function_space
        nodes = space.tabulate_dof_coordinates()
        pieces = Triangulation(nodes[:, 0], nodes[:, 1], space.dofmap.list)

        figure = Style.figure(FigureSize.WIDE)
        figure.set_layout_engine(
            "constrained", h_pad=self.EDGE_PAD, w_pad=self.EDGE_PAD
        )
        left, right = figure.subplots(1, 2)

        stripes = left.tripcolor(
            cells,
            facecolors=np.where(red, 0.0, 1.0),
            cmap=ListedColormap([Palette.DEEP_RED.value, Palette.SNOW_WHITE.value]),
            norm=Normalize(0.0, 1.0),
            edgecolors="face",
            linewidth=0.3,
        )
        left.plot(
            *self.outline.exterior.xy,
            color=Palette.NIGHT_BLUE.value,
            linewidth=1.0,
        )
        left.set_title(r"conductivity $\kappa$")
        colourbar = figure.colorbar(stripes, ax=left, shrink=0.7, ticks=[0.25, 0.75])
        colourbar.set_ticklabels([rf"$\kappa = {low:g}$", rf"$\kappa = {high:g}$"])

        heat = right.tripcolor(
            pieces,
            self.solution.x.array,
            cmap=Colormap.WARM.value,
            norm=Normalize(0.0, float(self.solution.x.array.max())),
            shading="gouraud",
        )
        right.set_title(r"solution $u_h$")
        figure.colorbar(heat, ax=right, shrink=0.7)

        for axes in (left, right):
            axes.set_aspect("equal")
            axes.set_axis_off()
        return figure
