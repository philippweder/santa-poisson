import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import scipy.sparse
from matplotlib import patheffects
from matplotlib.colors import LogNorm, Normalize
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from numpy.typing import NDArray

from advent.style.colormap import Colormap
from advent.style.figure_size import FigureSize
from advent.style.palette import Palette
from advent.style.style import Style


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class SnowFigure:
    """
    The picture of the day: the coefficient, corrected basis functions, the solution.

    Three panels in a row, each with its own colour bar. The left one is the
    coefficient of snow crystals on its fine cells. The middle one shows
    ``max_i |φ̃_i|`` for the four interior coarse nodes next to the corners, on a
    logarithmic colour scale, with the patch of each node outlined: the function
    peaks close to its node, falls off over the cells around it and decays inside the
    patch, and is exactly 0 outside it. Its peak value is not 1, as the corrector
    changes the hat, and can exceed 1, where the colour scale clips it. The right one is
    the LOD solution in the warm map. The relative energy error against the fine
    solution for each number of layers is printed under the panels.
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

    MIN_COARSE_CELLS: ClassVar[int] = 4
    """The fewest coarse cells along a side: the nodes of ``nodes`` are interior."""

    FLOOR: ClassVar[float] = 1.0e-4
    """The smallest value on the colour scale of the middle panel; a picture choice."""

    coarse_cells: int
    """The number of coarse cells along a side of the square, ``N_H``."""

    layers: int
    """The number of layers of the patches of the solution that is drawn, ``k``."""

    coefficient: NDArray[np.float64]
    """The value of ``a`` on each fine cell, the first axis fastest."""

    basis: scipy.sparse.csc_matrix
    """The corrected basis of the solution that is drawn, as columns of fine values."""

    solution: NDArray[np.float64]
    """The LOD solution at the fine nodes, the first axis fastest."""

    errors: dict[int, float]
    """The relative energy error against the fine solution, by number of layers."""

    def __post_init__(self) -> None:
        """
        Refuse errors that cannot be printed as shares, and a grid of one cell.

        :raises ValueError: If ``coarse_cells`` is below ``MIN_COARSE_CELLS``,
            ``errors`` is empty, or an error is not finite or is negative.
        """
        if self.coarse_cells < self.MIN_COARSE_CELLS:
            raise ValueError(
                f"coarse_cells must be at least {self.MIN_COARSE_CELLS}, got "
                f"{self.coarse_cells}"
            )
        if not self.errors:
            raise ValueError("errors must not be empty")
        for layers, error in self.errors.items():
            if not (math.isfinite(error) and error >= 0.0):
                raise ValueError(
                    f"the error for k={layers} must be finite and not negative, "
                    f"got {error}"
                )

    @property
    def nodes(self) -> list[tuple[int, int]]:
        """
        The coarse nodes ``(i, j)`` of the middle panel: the ones next to the corners.

        The patch of node ``i`` along an axis spans the coarse cells ``i - k - 1`` to
        ``i + k + 1``, cut off by the boundary. For ``i = 1`` and ``i = N_H - 1`` those
        are ``0`` to ``k + 2`` and ``N_H - k - 2`` to ``N_H``, which do not overlap if
        ``N_H`` is at least ``2 k + 4``, as for the defaults. Otherwise the panel shows
        the larger of the overlapping functions.
        """
        last = self.coarse_cells - 1
        return [(1, 1), (last, 1), (1, last), (last, last)]

    def draw(self) -> Figure:
        """
        Draw the three panels.

        :returns: The figure.
        """
        cells = round(math.sqrt(self.coefficient.size))
        side = cells + 1
        figure = Style.figure(FigureSize.WIDE)
        figure.set_layout_engine(
            "constrained", h_pad=self.EDGE_PAD, w_pad=self.EDGE_PAD
        )
        coefficient, basis, solution = figure.subplots(1, 3)
        extent = (0.0, 1.0, 0.0, 1.0)

        image = coefficient.imshow(
            self.coefficient.reshape(cells, cells),
            origin="lower",
            extent=extent,
            cmap=Colormap.COLD.colormap,
            norm=Normalize(
                float(self.coefficient.min()), float(self.coefficient.max())
            ),
            interpolation="nearest",
        )
        coefficient.set_title(r"coefficient $a$")
        figure.colorbar(
            image,
            ax=coefficient,
            location="bottom",
            ticks=[float(self.coefficient.min()), float(self.coefficient.max())],
            format="%.0f",
            **self.BAR_STYLE,
        )

        columns = [i + j * (self.coarse_cells + 1) for i, j in self.nodes]
        functions = np.abs(self.basis[:, columns].toarray()).max(axis=1)
        image = basis.imshow(
            np.maximum(functions, self.FLOOR).reshape(side, side),
            origin="lower",
            extent=extent,
            cmap=Colormap.COLD.colormap,
            norm=LogNorm(self.FLOOR, 1.0),
            interpolation="bilinear",
        )
        basis.set_title(r"corrected basis $|\tilde\phi_i|$, patches")
        figure.colorbar(image, ax=basis, location="bottom", **self.BAR_STYLE)
        halo = [patheffects.withStroke(linewidth=3.2, foreground=Palette.NIGHT_BLUE)]
        reach = self.layers + 1
        for i, j in self.nodes:
            low_x, high_x = max(0, i - reach), min(self.coarse_cells, i + reach)
            low_y, high_y = max(0, j - reach), min(self.coarse_cells, j + reach)
            outline = Rectangle(
                (low_x / self.coarse_cells, low_y / self.coarse_cells),
                (high_x - low_x) / self.coarse_cells,
                (high_y - low_y) / self.coarse_cells,
                fill=False,
                edgecolor=Palette.GOLD,
                linewidth=1.4,
            )
            outline.set_path_effects(halo)
            basis.add_patch(outline)

        image = solution.imshow(
            self.solution.reshape(side, side),
            origin="lower",
            extent=extent,
            cmap=Colormap.WARM.colormap,
            norm=Normalize(0.0, float(self.solution.max())),
            interpolation="bilinear",
        )
        solution.set_title(rf"LOD solution ($k={self.layers}$)")
        figure.colorbar(image, ax=solution, location="bottom", **self.BAR_STYLE)

        for axes in (coefficient, basis, solution):
            axes.set_aspect("equal")
            axes.set_axis_off()
        shares = ",   ".join(
            rf"$k={layers}$: {error:.1%}"
            for layers, error in sorted(self.errors.items())
        )
        figure.supxlabel(f"relative energy error of the LOD solution\n{shares}")
        return figure
