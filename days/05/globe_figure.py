from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from dolfinx import fem
from matplotlib import patheffects
from matplotlib.figure import Figure
from matplotlib.tri import Triangulation
from numpy.typing import NDArray

from advent.style.colormap import Colormap
from advent.style.figure_size import FigureSize
from advent.style.palette import Palette
from advent.style.style import Style


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class GlobeFigure:
    """The picture of day 5: a function on curved triangles, sampled inside each."""

    EDGE_POINTS: ClassVar[int] = 64
    """The number of points of each drawn element edge, which is a curve."""

    MARGIN: ClassVar[float] = 1.12
    """
    The half-width of the drawn square, in units of the radius of the unit disc.

    The disc then lies inside the central 840 of the 900 pixel rows of the figure, the
    rows that the preview of 1200 by 630 pixels keeps.
    """

    function: fem.Function
    """The function to draw, in a Lagrange space on a mesh of curved triangles."""

    samples: int
    """The number of sample intervals along each side of the reference triangle."""

    def __post_init__(self) -> None:
        """
        Refuse a number of samples below one.

        :raises ValueError: If ``samples`` is below 1.
        """
        if self.samples < 1:
            raise ValueError(f"samples must be at least 1, got {self.samples}")

    def draw(self) -> Figure:
        """
        Draw the function in the warm colour map with the element edges over it.

        Each element is sampled on a regular grid of its reference triangle, mapped to
        the curved element, and the function is evaluated by the element's own
        polynomial there. The edges are lines in the dark blue of the calendar with a
        light halo, which stay readable on both ends of the colour map.

        :returns: The figure, in the wide format of the calendar.
        """
        points, triangles, values = self._sample()
        peak = float(np.max(np.abs(values)))

        figure = Style.figure(FigureSize.WIDE)
        axes = figure.subplots()
        image = axes.tripcolor(
            Triangulation(points[:, 0], points[:, 1], triangles),
            values,
            shading="gouraud",
            cmap=Colormap.WARM.colormap,
            vmin=-peak,
            vmax=peak,
        )
        halo = [patheffects.withStroke(linewidth=3.0, foreground=Palette.SNOW_WHITE)]
        for edge in self._edges():
            axes.plot(
                edge[:, 0],
                edge[:, 1],
                color=Palette.NIGHT_BLUE,
                linewidth=1.0,
                path_effects=halo,
            )
        axes.set_xlim(-self.MARGIN, self.MARGIN)
        axes.set_ylim(-self.MARGIN, self.MARGIN)
        axes.set_aspect("equal")
        axes.set_axis_off()
        figure.colorbar(image, cax=axes.inset_axes((1.02, 0.15, 0.03, 0.7)), label="u")

        return figure

    def _push_forward(self, reference: NDArray[np.float64]) -> NDArray[np.float64]:
        """
        Map points of the unit triangle to the plane, in every element.

        :param reference: The points, of shape ``(m, 2)``.
        :returns: The images, of shape ``(cells, m, 2)``.
        """
        geometry = self.function.function_space.mesh.geometry
        return np.array(
            [
                geometry.cmaps[0].push_forward(reference, geometry.x[nodes, :2])
                for nodes in geometry.dofmap
            ]
        )

    def _sample(
        self,
    ) -> tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.float64]]:
        """
        Sample every element on a regular grid of the reference triangle.

        The grid has ``samples`` intervals along each side. Its small triangles join
        neighbouring samples, so that the colour can be interpolated between them.

        :returns: The sample points in the plane, of shape ``(cells * m, 2)``; the
            corners of the small triangles, as indices of the points, of shape
            ``(k, 3)``; and the value of the function at the points.
        """
        steps = self.samples
        nodes = [(i, j) for j in range(steps + 1) for i in range(steps + 1 - j)]
        index = {node: number for number, node in enumerate(nodes)}
        reference = np.array(nodes, dtype=np.float64) / steps
        small = np.array(
            [
                [index[corner] for corner in corners]
                for (i, j) in nodes
                for corners in (
                    ((i, j), (i + 1, j), (i, j + 1)),
                    ((i + 1, j), (i + 1, j + 1), (i, j + 1)),
                )
                if all(corner in index for corner in corners)
            ],
            dtype=np.int64,
        )

        mapped = self._push_forward(reference)
        cells, count = mapped.shape[0], mapped.shape[1]
        points = np.zeros((cells * count, 3))
        points[:, :2] = mapped.reshape(-1, 2)
        owner = np.repeat(np.arange(cells, dtype=np.int32), count)
        values = self.function.eval(points, owner)[:, 0]
        offsets = count * np.arange(cells, dtype=np.int64)
        triangles = (small[None, :, :] + offsets[:, None, None]).reshape(-1, 3)

        return points[:, :2], triangles, values

    def _edges(self) -> list[NDArray[np.float64]]:
        """
        Return the three edges of every element as curves in the plane.

        An edge shared by two elements is returned twice, once for each. Both curves
        are the same line, so the drawing does not show it.

        :returns: One array of shape ``(EDGE_POINTS, 2)`` per edge.
        """
        corners = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        t = np.linspace(0.0, 1.0, self.EDGE_POINTS)[:, None]
        edges: list[NDArray[np.float64]] = []
        for start, end in ((0, 1), (1, 2), (2, 0)):
            edges.extend(
                self._push_forward((1.0 - t) * corners[start] + t * corners[end])
            )

        return edges
