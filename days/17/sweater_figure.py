import math
from dataclasses import dataclass
from typing import ClassVar

import dolfinx.fem
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.figure import Figure
from matplotlib.tri import Triangulation

from advent.style.colormap import Colormap
from advent.style.figure_size import FigureSize
from advent.style.palette import Palette
from advent.style.style import Style


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class SweaterFigure:
    """
    The picture of the day: the sweater, and the fine and homogenised solutions.

    Three panels in a row. The left one is the coefficient ``a(x / ε)``, with its own
    colour bar for its two values, and every stitch of every period is drawn. The two
    others are the fine solution ``u_ε`` and the homogenised solution ``u_0``, in the
    warm map on one shared colour range from 0 to the largest value of the two, with
    one colour bar for both. The relative ``L²`` difference of the two is printed
    under the panels.
    """

    EDGE_PAD: ClassVar[float] = 0.25
    """
    The space to keep free at the edge of the figure, in inches.

    The preview of a ``FigureSize.WIDE`` figure crops 0.15 in at the top and at the
    bottom, so this is a little more, as on days 02 and 03.
    """

    BAR_STYLE: ClassVar[dict[str, float]] = {
        "fraction": 0.05,
        "pad": 0.02,
        "aspect": 25,
    }
    """The matplotlib keywords for the thickness, gap and length of a colour bar."""

    coefficient: dolfinx.fem.Function
    """The coefficient ``a(x / ε)`` in discontinuous P0 on the fine mesh."""

    fine: dolfinx.fem.Function
    """The fine solution ``u_ε`` in P1 on the fine mesh."""

    homogenised: dolfinx.fem.Function
    """The homogenised solution ``u_0`` in P1 on the fine mesh."""

    distance: float
    """The relative ``L²`` difference of the two solutions."""

    def __post_init__(self) -> None:
        """
        Refuse a distance that cannot be printed as a share.

        :raises ValueError: If ``distance`` is not finite or is negative.
        """
        if not (math.isfinite(self.distance) and self.distance >= 0.0):
            raise ValueError(
                f"distance must be finite and not negative, got {self.distance}"
            )

    def draw(self) -> Figure:
        """
        Draw the three panels.

        :returns: The figure.
        """
        coefficient_space = self.coefficient.function_space
        mesh = coefficient_space.mesh
        points = mesh.geometry.x
        cells = Triangulation(points[:, 0], points[:, 1], mesh.geometry.dofmap)
        values = self.coefficient.x.array[coefficient_space.dofmap.list[:, 0]]
        low, high = float(values.min()), float(values.max())

        space = self.fine.function_space
        nodes = space.tabulate_dof_coordinates()
        nodal = Triangulation(nodes[:, 0], nodes[:, 1], space.dofmap.list)
        peak = float(max(self.fine.x.array.max(), self.homogenised.x.array.max()))

        figure = Style.figure(FigureSize.WIDE)
        figure.set_layout_engine(
            "constrained",
            h_pad=self.EDGE_PAD,
            w_pad=self.EDGE_PAD,
        )
        sweater, fine, homogenised = figure.subplots(1, 3)

        stitches = sweater.tripcolor(
            cells,
            facecolors=values,
            cmap=ListedColormap([Palette.NIGHT_BLUE.value, Palette.SNOW_WHITE.value]),
            norm=Normalize(low, high),
            edgecolors="face",
            linewidth=0.2,
        )
        sweater.set_title(r"sweater $a(x/\varepsilon)$")
        stitch_bar = figure.colorbar(
            stitches,
            ax=sweater,
            location="bottom",
            ticks=[0.75 * low + 0.25 * high, 0.25 * low + 0.75 * high],
            **self.BAR_STYLE,
        )
        stitch_bar.set_ticklabels([f"{low:g}", f"{high:g}"])

        norm = Normalize(0.0, peak)
        for axes, function, title in (
            (fine, self.fine, r"fine $u_\varepsilon$"),
            (homogenised, self.homogenised, r"homogenised $u_0$"),
        ):
            image = axes.tripcolor(
                nodal,
                function.x.array,
                cmap=Colormap.WARM.colormap,
                norm=norm,
                shading="gouraud",
            )
            axes.set_title(title)
        figure.colorbar(
            image, ax=[fine, homogenised], location="bottom", **self.BAR_STYLE
        )

        for axes in (sweater, fine, homogenised):
            axes.set_aspect("equal")
            axes.set_axis_off()
        figure.supxlabel(
            rf"$\|u_\varepsilon - u_0\|_{{L^2}}\,/\,\|u_0\|_{{L^2}} = "
            rf"{self.distance:.3f}$"
        )
        return figure
