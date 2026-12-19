import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import shapely
import shapely.affinity
from numpy.typing import NDArray

from advent.shapes.shape import Shape
from advent.shapes.snowflake import Snowflake
from crystal_scatter import CrystalScatter


@dataclass(frozen=True, slots=True, kw_only=True)
class SnowCoefficient:
    """
    The coefficient of the day: snow crystals of a high value on a flat background.

    The coefficient is ``BACKGROUND`` on the unit square and ``contrast`` times that
    on each of a seeded random scatter of ``Snowflake(arm_width=ARM_WIDTH)`` crystals,
    each about ``CRYSTAL_CELLS`` coarse cells across and turned at random. It is
    constant on every fine cell, with the value of the smoothed indicator of the
    crystals at the cell centre, so the arms are many fine cells long and a few wide
    and show in the solution, instead of one random value per fine cell. The crystals
    lie inside the square and do not touch.
    """

    BACKGROUND: ClassVar[float] = 1.0
    """The coefficient away from the crystals, alpha."""

    ARM_WIDTH: ClassVar[float] = 0.15
    """
    The ``arm_width`` of the snowflake, as a fraction of the length of an arm.

    The Specification of the day fixes it: the default 0.06 gives arms about a fine
    cell wide on the default grids, which the solution would not show.
    """

    CRYSTAL_CELLS: ClassVar[float] = 1.0
    """The larger side of the bounding box of an unturned crystal, in coarse cells."""

    GAP_CELLS: ClassVar[float] = 0.1
    """
    The smallest distance between the discs that hold two crystals, in coarse cells.

    A picture choice: it keeps neighbouring crystals visibly apart.
    """

    MAX_COVERAGE: ClassVar[float] = 0.45
    """
    The largest share of the area for the discs that ``capacity`` allows; a heuristic.

    Random sequential placement of discs jams near 0.55, and slowly. Staying below
    0.45 keeps the tries of ``CrystalScatter`` ample, as a run over seeds showed.
    """

    EDGE_CELLS: ClassVar[float] = 0.25
    """
    The width of the smoothed edge of a crystal, in fine cells; a picture choice.

    The indicator is ``(1 - tanh(φ / width)) / 2``. At the centre of a cell half a cell
    inside the edge it is 0.98 of its full value, so the edge is nearly sharp.
    """

    WINDOW_CELLS: ClassVar[float] = 4.0
    """
    The margin of the window around a crystal where its indicator is evaluated.

    Outside it ``φ`` exceeds this many cells, so the indicator is below
    ``1 / (1 + exp(2 WINDOW_CELLS / EDGE_CELLS))``, about ``1e-14``: left out.
    """

    coarse_cells: int
    """The number of coarse cells along a side of the square, ``N_H``."""

    fine_per_coarse: int
    """The number of fine cells along a side of a coarse cell, ``n_f``."""

    contrast: float
    """The ratio ``β`` over alpha of the crystals to the background."""

    crystals: int
    """The number of crystals."""

    seed: int
    """The seed of the scatter."""

    def __post_init__(self) -> None:
        """
        Refuse grids and a contrast that cannot define the coefficient.

        :raises ValueError: If ``coarse_cells`` or ``fine_per_coarse`` is below 1,
            ``contrast`` is not finite and above 1, or ``crystals`` is below 1.
        """
        if self.coarse_cells < 1 or self.fine_per_coarse < 1:
            raise ValueError(
                "coarse_cells and fine_per_coarse must be at least 1, got "
                f"{self.coarse_cells} and {self.fine_per_coarse}"
            )
        if not 1.0 < self.contrast < math.inf:
            raise ValueError(
                f"contrast must be finite and above 1, got {self.contrast}"
            )
        if self.crystals < 1:
            raise ValueError(f"crystals must be at least 1, got {self.crystals}")

    @classmethod
    def template(cls) -> Shape:
        """
        Return the crystal, unturned and unscaled.

        :returns: ``Snowflake(arm_width=ARM_WIDTH)`` in the frame of the shape
            builders: centred at the origin, the larger side of its bounding box 1.
        """
        return Snowflake(arm_width=cls.ARM_WIDTH).build()

    @classmethod
    def arm_cells(cls, *, fine_per_coarse: int) -> float:
        """
        Return the width of an arm of a crystal, in fine cells.

        The arm along the first axis is the only part of the crystal that the segment
        from the centre to ``(1, 0)`` meets, and its flat end is at distance 1 from the
        centre before ``Shape.normalised`` scales the crystal. So the length of that
        segment inside the template is the scale factor ``s`` of the normalisation, and
        the arm, ``ARM_WIDTH`` wide before it, is ``ARM_WIDTH * s`` wide after it, in
        units of the larger side of the crystal.

        :param fine_per_coarse: The number of fine cells along a side of a coarse cell.
        :returns: ``ARM_WIDTH * s * CRYSTAL_CELLS * fine_per_coarse``.
        """
        axis = shapely.LineString([(0.0, 0.0), (1.0, 0.0)])
        scale = float(cls.template().polygon.intersection(axis).length)
        return cls.ARM_WIDTH * scale * cls.CRYSTAL_CELLS * fine_per_coarse

    @classmethod
    def radius(cls, *, coarse_cells: int) -> float:
        """
        Return the radius of the disc about the centre that holds a crystal.

        The crystal is symmetric about its centre, the origin of the template, so
        the disc about that point through the farthest vertex of the template holds it
        whatever the turn, and scaling by ``CRYSTAL_CELLS / coarse_cells`` scales it.

        :param coarse_cells: The number of coarse cells along a side of the square.
        :returns: The radius, in units of the side of the square.
        """
        corners = np.asarray(cls.template().polygon.exterior.coords)
        return float(np.max(np.hypot(corners[:, 0], corners[:, 1]))) * (
            cls.CRYSTAL_CELLS / coarse_cells
        )

    @classmethod
    def capacity(cls, *, coarse_cells: int) -> int:
        """
        Return the most crystals that the placement is expected to fit.

        Each crystal keeps a disc of radius ``r + GAP / 2`` to itself, ``r`` the radius
        that ``radius`` gives and ``GAP`` the gap between discs, and its centre lies in
        the square of side ``1 - 2 r``. The discs may take ``MAX_COVERAGE`` of the area
        of that square, counting the whole of each disc.

        :param coarse_cells: The number of coarse cells along a side of the square.
        :returns: ``⌊MAX_COVERAGE (1 - 2 r)² / (π (r + GAP / 2)²)⌋``.
        """
        radius = cls.radius(coarse_cells=coarse_cells)
        own = math.pi * (radius + 0.5 * cls.GAP_CELLS / coarse_cells) ** 2
        return math.floor(cls.MAX_COVERAGE * (1.0 - 2.0 * radius) ** 2 / own)

    @property
    def cells(self) -> int:
        """The number of fine cells along a side of the square."""
        return self.coarse_cells * self.fine_per_coarse

    def values(self) -> NDArray[np.float64]:
        """
        Draw the coefficient on the fine cells.

        :returns: The value on each fine cell, shape ``(cells * cells,)``, the first
            axis fastest, as gridlod orders cells.
        """
        radius = self.radius(coarse_cells=self.coarse_cells)
        scatter = CrystalScatter.draw(
            count=self.crystals,
            seed=self.seed,
            radius=radius,
            gap=self.GAP_CELLS / self.coarse_cells,
        )
        spacing = 1.0 / self.cells
        template = self.template()
        scale = self.CRYSTAL_CELLS / self.coarse_cells
        margin = radius + self.WINDOW_CELLS * spacing
        field = np.zeros((self.cells, self.cells))
        for index in range(scatter.count):
            centre_x, centre_y = scatter.centres[:, index]
            crystal = Shape(
                polygon=shapely.affinity.rotate(
                    template.polygon,
                    scatter.angles[index],
                    origin=(0.0, 0.0),
                    use_radians=True,
                )
            ).scaled(scale)
            crystal = crystal.translated(dx=centre_x, dy=centre_y)

            first_x = max(0, math.floor((centre_x - margin) / spacing))
            last_x = min(self.cells, math.ceil((centre_x + margin) / spacing))
            first_y = max(0, math.floor((centre_y - margin) / spacing))
            last_y = min(self.cells, math.ceil((centre_y + margin) / spacing))
            xs = (np.arange(first_x, last_x) + 0.5) * spacing
            ys = (np.arange(first_y, last_y) + 0.5) * spacing
            points = np.stack(np.meshgrid(xs, ys))
            field[first_y:last_y, first_x:last_x] += crystal.indicator(
                points, width=self.EDGE_CELLS * spacing
            )
        return (self.BACKGROUND * (1.0 + (self.contrast - 1.0) * field)).ravel()
