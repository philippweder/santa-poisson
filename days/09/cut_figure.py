from dataclasses import dataclass
from typing import ClassVar

import cutfemx
import matplotlib.collections
import matplotlib.colors
import matplotlib.lines
import matplotlib.patches
import matplotlib.patheffects
import matplotlib.tri
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from numpy.typing import NDArray

from advent.style.colormap import Colormap
from advent.style.figure_size import FigureSize
from advent.style.palette import Palette
from advent.style.style import Style
from cut_domain import CutDomain
from cut_solver import CutSolver


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
# housestyle: ignore[dataclass-unvalidated] any solution of the domain is legal
class CutFigure:
    """
    The picture of a cut solution: the background mesh beside the solution.

    The left panel shows the background mesh near the top tip of the snowflake, where
    the cells are large enough to count. The cells that the boundary cuts are filled in
    gold, the other cells of the active mesh in green, and the quadrature points of the
    cut cells are dots. The right panel shows ``u_h`` on the whole discrete domain on
    ``Colormap.WARM``, with the discrete boundary on top and a box around the part the
    left panel shows. Both are drawn in ``Palette.NIGHT_BLUE`` with a
    ``Palette.SNOW_WHITE`` halo, since neither colour alone is readable on both ends of
    the colour map.
    """

    EDGE_PAD: ClassVar[float] = 0.25
    """
    The space to keep free at the edge of the figure, in inches.

    The preview of a ``FigureSize.WIDE`` figure crops 0.15 in at the top and at the
    bottom, so this is a little more, as on days 02 and 03.
    """

    ZOOM_CENTRE: ClassVar[tuple[float, float]] = (0.0, 0.395)
    """The centre of the part the left panel shows: the top tip, in snowflake units."""

    ZOOM_WIDTH: ClassVar[float] = 0.22
    """The side of the square part the left panel shows, with the snowflake 1 high."""

    MESH_LINE_WIDTH: ClassVar[float] = 0.4
    """The width in points of an edge of the background mesh."""

    MESH_LINE_ALPHA: ClassVar[float] = 0.4
    """The opacity of an edge of the background mesh; a choice for the picture."""

    POINT_SIZE: ClassVar[float] = 3.0
    """The area in square points of a dot of the quadrature points."""

    LINE_WIDTH: ClassVar[float] = 1.0
    """The width in points of the discrete boundary."""

    HALO_WIDTH: ClassVar[float] = 2.2
    """The width in points of the light halo of the discrete boundary."""

    domain: CutDomain
    """The cut domain."""

    solution: CutSolver.Solution
    """The solution on the domain."""

    def draw(self) -> Figure:
        """
        Draw the background mesh and the solution.

        :returns: A new figure in the calendar style.
        """
        Style.use()
        figure = Style.figure(FigureSize.WIDE)
        figure.set_layout_engine(
            "constrained", h_pad=self.EDGE_PAD, w_pad=self.EDGE_PAD
        )
        left, right = figure.subplots(1, 2)

        self._background(left)
        self._solution(figure, right)

        centre_x, centre_y = self.ZOOM_CENTRE
        half = 0.5 * self.ZOOM_WIDTH
        left.set_xlim(centre_x - half, centre_x + half)
        left.set_ylim(centre_y - half, centre_y + half)
        x, y = self.domain.mesh.geometry.x[:, 0], self.domain.mesh.geometry.x[:, 1]
        right.set_xlim(x.min(), x.max())
        right.set_ylim(y.min(), y.max())
        for axes in (left, right):
            axes.set_aspect("equal")
            axes.set_axis_off()
        return figure

    def _background(self, axes: Axes) -> None:
        """
        Draw the background mesh, its cut cells and their quadrature points.

        :param axes: The axes to draw on.
        """
        mesh = self.domain.mesh
        triangulation = matplotlib.tri.Triangulation(
            mesh.geometry.x[:, 0], mesh.geometry.x[:, 1], mesh.geometry.dofmaps[0]
        )
        cut_mesh = cutfemx.create_cut_mesh(self.domain.cut_data, "phi<0")
        cut_cells = np.unique(cut_mesh.parent_index[cut_mesh.is_cut_cell.astype(bool)])
        kind = np.zeros(triangulation.triangles.shape[0])
        kind[self.solution.active_cells] = 1.0
        kind[cut_cells] = 2.0
        fills = matplotlib.colors.ListedColormap(
            [Palette.SNOW_WHITE.value, Palette.FOREST_GREEN.value, Palette.GOLD.value]
        )
        axes.tripcolor(
            triangulation,
            facecolors=kind,
            cmap=fills,
            vmin=0.0,
            vmax=2.0,
            rasterized=True,
        )
        axes.triplot(
            triangulation,
            color=Palette.NIGHT_BLUE.value,
            linewidth=self.MESH_LINE_WIDTH,
            alpha=self.MESH_LINE_ALPHA,
            rasterized=True,
        )
        points = self.domain.domain_rules.physical_points
        axes.scatter(
            points[0],
            points[1],
            s=self.POINT_SIZE,
            color=Palette.NIGHT_BLUE.value,
            linewidths=0.0,
            rasterized=True,
        )
        axes.set_title("background mesh, zoomed")
        axes.legend(
            handles=[
                matplotlib.patches.Patch(
                    facecolor=Palette.GOLD.value, label="cut cells"
                ),
                matplotlib.patches.Patch(
                    facecolor=Palette.FOREST_GREEN.value, label="uncut active cells"
                ),
                matplotlib.lines.Line2D(
                    [],
                    [],
                    marker=".",
                    linestyle="",
                    color=Palette.NIGHT_BLUE.value,
                    label="cut-cell quadrature points",
                ),
            ],
            loc="upper center",
            bbox_to_anchor=(0.5, 0.0),
            ncols=3,
            frameon=False,
            fontsize="x-small",
            columnspacing=1.0,
            handletextpad=0.4,
        )

    def _solution(self, figure: Figure, axes: Axes) -> None:
        """
        Draw the solution on the discrete domain and its boundary, with a colour bar.

        :param figure: The figure that holds the colour bar.
        :param axes: The axes to draw on.
        """
        cut_data = self.domain.cut_data
        pieces = cutfemx.create_cut_mesh(cut_data, "phi<0")
        values = cutfemx.fem.cut_function(self.solution.function, pieces)
        coordinates = values.function_space.tabulate_dof_coordinates()
        triangulation = matplotlib.tri.Triangulation(
            coordinates[:, 0], coordinates[:, 1], values.function_space.dofmap.list
        )
        # The datum is 0, and the weak condition leaves small negative values near the
        # edge, which the colour map clips at its dark end.
        image = axes.tripcolor(
            triangulation,
            values.x.array,
            shading="gouraud",
            cmap=Colormap.WARM.value,
            vmin=0.0,
            rasterized=True,
        )
        figure.colorbar(image, ax=axes, shrink=0.7)
        axes.set_title("solution $u_h$")

        halo = matplotlib.patheffects.withStroke(
            linewidth=self.HALO_WIDTH, foreground=Palette.SNOW_WHITE.value
        )
        contour = cutfemx.create_cut_mesh(cut_data, "phi=0").mesh
        axes.add_collection(
            matplotlib.collections.LineCollection(
                self._segments(contour.geometry.x, contour.geometry.dofmaps[0]),
                colors=Palette.NIGHT_BLUE.value,
                linewidths=self.LINE_WIDTH,
                path_effects=[halo],
            )
        )
        centre_x, centre_y = self.ZOOM_CENTRE
        half = 0.5 * self.ZOOM_WIDTH
        axes.add_patch(
            matplotlib.patches.Rectangle(
                (centre_x - half, centre_y - half),
                self.ZOOM_WIDTH,
                self.ZOOM_WIDTH,
                fill=False,
                edgecolor=Palette.NIGHT_BLUE.value,
                linewidth=self.LINE_WIDTH,
                path_effects=[halo],
            )
        )

    @staticmethod
    def _segments(
        vertices: NDArray[np.float64], edges: NDArray[np.int32]
    ) -> NDArray[np.float64]:
        """
        Return the end points of each edge of a mesh of segments.

        :param vertices: The coordinates of the vertices, shape ``(n, 3)``.
        :param edges: The vertex indices of each edge, shape ``(m, 2)``.
        :returns: The in-plane end points, shape ``(m, 2, 2)``.
        """
        return vertices[edges][:, :, :2]
