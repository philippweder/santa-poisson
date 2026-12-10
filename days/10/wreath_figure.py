from dataclasses import dataclass
from typing import ClassVar

import dolfinx.fem
import numpy as np
from matplotlib import patheffects
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.figure import Figure

from advent.style.colormap import Colormap
from advent.style.figure_size import FigureSize
from advent.style.palette import Palette
from advent.style.style import Style
from annulus import Annulus
from garland import Garland
from isogeometric_solver import IsogeometricSolver


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class WreathFigure:
    """
    The garland beside the wreath: the datum on the left, the solution on the right.

    Both panels use the warm map on the range of the datum, ``-1`` to ``1``, so a
    colour means the same value in both. The left panel draws the datum
    ``sin(kθ)`` as a band along the outer circle, with the inner circle, where the
    datum is 0, in the green of the palette. The right panel draws ``u`` on the exact
    annulus, with the element lines of the physical mesh drawn faintly. The surface is
    sampled on a grid of the parameters and drawn with Gouraud shading, which is a
    picture of the solution and not a second discretisation.
    """

    EDGE_PAD: ClassVar[float] = 0.25
    """
    The space to keep free at the edge of the figure, in inches.

    The preview of a ``FigureSize.WIDE`` figure crops 0.15 in at the top and at the
    bottom, so this is a little more, as on days 02 and 03.
    """

    ANGLE_SAMPLES: ClassVar[int] = 721
    """The sample points round the circle, the seam counted at both ends."""

    RADIUS_SAMPLES: ClassVar[int] = 49
    """The sample points across the ring."""

    BAND_WIDTH: ClassVar[float] = 0.12
    """The width of the band of the garland, as a fraction of the outer radius."""

    EXTENT_MARGIN: ClassVar[float] = 0.03
    """
    The space kept free beyond the band, as a fraction of its outer radius.

    A limit at the band's edge makes the axes cut its outline in half. A heuristic: a
    few times the half width of that outline on a panel of this size.
    """

    solver: IsogeometricSolver
    """The solver on the mesh of the picture."""

    function: dolfinx.fem.Function
    """The weighted solution, as ``IsogeometricSolver.solve_garland`` returns it."""

    annulus: Annulus
    """The annulus of the solver."""

    garland: Garland
    """The problem, for its radii and its number of waves."""

    def __post_init__(self) -> None:
        """
        Refuse an annulus and a garland of different rings.

        The left panel draws the radii of ``garland`` and the right one those of
        ``annulus``, so a mismatch would give a picture that contradicts itself. That
        ``function`` comes from a solver on ``annulus`` is not checked.

        :raises ValueError: If the radii differ.
        """
        if (self.annulus.inner_radius, self.annulus.outer_radius) != (
            self.garland.inner_radius,
            self.garland.outer_radius,
        ):
            raise ValueError("the annulus and the garland have different radii")

    def figure(self) -> Figure:
        """
        Draw both panels.

        :returns: The figure, in ``FigureSize.WIDE``, with a colour bar for each panel.
        """
        norm = Normalize(-1.0, 1.0)
        colormap = Colormap.WARM.colormap
        figure = Style.figure(FigureSize.WIDE)
        figure.set_layout_engine(
            "constrained", h_pad=self.EDGE_PAD, w_pad=self.EDGE_PAD
        )
        left, right = figure.subplots(1, 2)
        mappable = ScalarMappable(norm=norm, cmap=colormap)

        self._draw_garland(left, norm=norm, colormap=colormap)
        left.set_title(rf"datum $\sin({self.garland.waves}\theta)$ on the outer circle")
        figure.colorbar(mappable, ax=left, shrink=0.7, ticks=[-1.0, 0.0, 1.0])

        self._draw_solution(right, norm=norm, colormap=colormap)
        right.set_title(r"solution $u$")
        figure.colorbar(mappable, ax=right, shrink=0.7, ticks=[-1.0, 0.0, 1.0])
        return figure

    def _draw_garland(
        self, axes: Axes, *, norm: Normalize, colormap: LinearSegmentedColormap
    ) -> None:
        """
        Draw the band of the datum and the inner circle.

        :param axes: The axes of the left panel.
        :param norm: The map from values to the unit interval.
        :param colormap: The colour map.
        """
        angle = np.linspace(0.0, 2.0 * np.pi, self.ANGLE_SAMPLES)
        outer = self.garland.outer_radius
        radius = np.array([outer, outer * (1.0 + self.BAND_WIDTH)])
        angles, radii = np.meshgrid(angle, radius, indexing="ij")
        axes.pcolormesh(
            radii * np.cos(angles),
            radii * np.sin(angles),
            np.sin(self.garland.waves * angles),
            shading="gouraud",
            cmap=colormap,
            norm=norm,
        )
        # The top of the warm map is the colour of the page, so the band is outlined.
        for edge in radius:
            axes.plot(
                edge * np.cos(angle),
                edge * np.sin(angle),
                color=Palette.NIGHT_BLUE.value,
                linewidth=1.2,
            )
        inner = self.garland.inner_radius
        axes.plot(
            inner * np.cos(angle),
            inner * np.sin(angle),
            color=Palette.FOREST_GREEN.value,
            linewidth=2.5,
        )
        axes.text(
            0.0,
            0.0,
            r"$u = 0$",
            color=Palette.FOREST_GREEN.value,
            ha="center",
            va="center",
        )
        self._finish(axes)

    def _draw_solution(
        self, axes: Axes, *, norm: Normalize, colormap: LinearSegmentedColormap
    ) -> None:
        """
        Draw ``u`` on the annulus, the element lines and the two circles.

        :param axes: The axes of the right panel.
        :param norm: The map from values to the unit interval.
        :param colormap: The colour map.
        """
        surface = self.annulus.nurbs()
        along = np.linspace(0.0, 1.0, self.ANGLE_SAMPLES)
        across = np.linspace(0.0, 1.0, self.RADIUS_SAMPLES)
        grid_along, grid_across = np.meshgrid(along, across, indexing="ij")
        parameters = np.stack([grid_along.ravel(), grid_across.ravel()], axis=1)
        values = self.solver.evaluate(self.function, parameters).reshape(
            grid_along.shape
        )
        points = surface(along, across)
        axes.pcolormesh(
            points[..., 0],
            points[..., 1],
            values,
            shading="gouraud",
            cmap=colormap,
            norm=norm,
        )

        knots_along, knots_across = (np.unique(knots) for knots in surface.knots)
        # The knots 0 and 1 of the angular direction are the same line, the seam.
        spokes = [
            surface(knot, np.array([0.0, 1.0]))[:, :2] for knot in knots_along[:-1]
        ]
        rings = [surface(along, knot)[:, :2] for knot in knots_across]
        halo = patheffects.withStroke(
            linewidth=1.0, foreground=Palette.SNOW_WHITE.value, alpha=0.25
        )
        lines = LineCollection(
            spokes + rings,
            colors=Palette.NIGHT_BLUE.value,
            linewidths=0.3,
            alpha=0.2,
        )
        lines.set_path_effects([halo])
        axes.add_collection(lines)
        for knot in (0.0, 1.0):
            outline = surface(along, knot)
            axes.plot(
                outline[:, 0],
                outline[:, 1],
                color=Palette.NIGHT_BLUE.value,
                linewidth=1.2,
                path_effects=[
                    patheffects.withStroke(
                        linewidth=2.8, foreground=Palette.SNOW_WHITE.value
                    )
                ],
            )
        self._finish(axes)

    def _finish(self, axes: Axes) -> None:
        """
        Give a panel the band's extent plus a margin, fix its aspect, hide its frame.

        Both panels share the extent, so the circles have the same size in both.

        :param axes: The panel to finish.
        """
        limit = (
            self.garland.outer_radius
            * (1.0 + self.BAND_WIDTH)
            * (1.0 + self.EXTENT_MARGIN)
        )
        axes.set_xlim(-limit, limit)
        axes.set_ylim(-limit, limit)
        axes.set_aspect("equal")
        axes.set_axis_off()
