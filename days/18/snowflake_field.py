import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import shapely
import shapely.affinity
from numpy.typing import NDArray

from advent.shapes.shape import Shape
from advent.shapes.snowflake import Snowflake


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class SnowflakeField:
    """
    The coefficient ``a``: background 1 with snowflakes of conductivity ``contrast``.

    Every snowflake lies wholly inside one coarse square, at least ``MARGIN`` of a
    coarse square away from its edges, and no two share a square. Two snowflakes in
    different squares are at least twice that margin apart, so they do not overlap.

    ``values`` gives ``a`` at any points, from ``Shape.indicator`` of each snowflake:
    ``a = 1 + (contrast - 1) * indicator``, so the coefficient is a pure function of
    position, and the solver and the checks each evaluate it at their own cell centres.
    """

    ARM_WIDTH: ClassVar[float] = 0.15
    """
    The width of an arm as a fraction of its length, in ``Snowflake``.

    A choice of the Specification of the day: the default of 0.06 is too thin for a
    mesh that resolves a snowflake in about a coarse square.
    """

    BRANCH_LENGTH: ClassVar[float] = 0.25
    """The length of a side branch as a fraction of an arm, in ``Snowflake``."""

    MARGIN: ClassVar[float] = 0.1
    """The least distance from a snowflake to the edge of its square, in squares."""

    INDICATOR_WIDTH: ClassVar[float] = 1.0e-9
    """
    The width of the smoothed indicator, in units of the side of the unit square.

    A choice: far below the smallest fine cell that ``Parameters`` allows, and far
    above the rounding of a coordinate, about ``1e-16``.
    """

    REACH: ClassVar[float] = 400.0 * INDICATOR_WIDTH
    """
    The distance from a snowflake beyond which its indicator is exactly 0.

    ``Shape.indicator`` is about ``exp(-2 d / w)`` at a distance ``d`` outside; at
    ``400 w`` that is below the smallest subnormal ``float64``.
    """

    inclusions: tuple[Shape, ...]
    """The snowflakes, each placed where it stands."""

    contrast: float
    """The conductivity of a snowflake relative to the background."""

    def __post_init__(self) -> None:
        """
        Refuse a contrast that is not above 1.

        :raises ValueError: If ``contrast`` is not finite and above 1.
        """
        if not (math.isfinite(self.contrast) and self.contrast > 1.0):
            raise ValueError(
                f"contrast must be finite and above 1, got {self.contrast}"
            )

    @classmethod
    def place(
        cls, *, coarse_cells: int, count: int, diameter: float, seed: int
    ) -> tuple[Shape, ...]:
        """
        Place ``count`` snowflakes, each in its own coarse square, at random.

        The squares are drawn without replacement. In its square a snowflake is turned
        by a random angle and shifted from the centre of the square by a random vector,
        as far as keeps it ``MARGIN`` of a square from every edge. A turned snowflake
        lies inside the circle about its centre through its farthest corner, so that
        circle is what has to fit.

        :param coarse_cells: The number of coarse squares along a side, ``N``.
        :param count: The number of snowflakes.
        :param diameter: The diameter of a snowflake, in coarse squares.
        :param seed: The seed of the random generator.
        :returns: The snowflakes, placed.
        :raises ValueError: If ``count`` is not from 1 to the number of squares, or
            ``diameter`` is not positive and small enough to fit the margin.
        """
        if not 1 <= count <= coarse_cells**2:
            raise ValueError(
                f"count must be from 1 to {coarse_cells**2} squares, got {count}"
            )
        radius = cls.circumradius(diameter / coarse_cells)
        slack = 0.5 / coarse_cells - cls.MARGIN / coarse_cells - radius
        if not (diameter > 0.0 and slack >= 0.0):
            raise ValueError(
                f"a snowflake of diameter {diameter} squares does not fit a square "
                f"with a margin of {cls.MARGIN}: its circumscribed circle has radius "
                f"{radius * coarse_cells:.4f} squares, and at most "
                f"{0.5 - cls.MARGIN} fits"
            )

        rng = np.random.default_rng(seed)
        squares = rng.choice(coarse_cells**2, size=count, replace=False)
        base = Snowflake(
            arm_width=cls.ARM_WIDTH, branch_length=cls.BRANCH_LENGTH
        ).build()
        factor = diameter / coarse_cells
        inclusions: list[Shape] = []
        for square in squares:
            row, column = divmod(int(square), coarse_cells)
            turned = shapely.affinity.rotate(
                base.polygon,
                rng.uniform(0.0, 2.0 * math.pi),
                origin=(0.0, 0.0),
                use_radians=True,
            )
            moved = Shape(polygon=turned).scaled(factor)
            shift = rng.uniform(-slack, slack, size=2)
            inclusions.append(
                moved.translated(
                    dx=(column + 0.5) / coarse_cells + shift[0],
                    dy=(row + 0.5) / coarse_cells + shift[1],
                )
            )
        return tuple(inclusions)

    @classmethod
    def circumradius(cls, diameter: float) -> float:
        """
        Return the radius of the circle about the centre through the farthest corner.

        :param diameter: The diameter of the snowflake, as a length.
        :returns: The radius of the circle, in the same unit.
        """
        base = Snowflake(arm_width=cls.ARM_WIDTH, branch_length=cls.BRANCH_LENGTH)
        corners = np.asarray(base.build().polygon.exterior.coords)
        return float(np.hypot(corners[:, 0], corners[:, 1]).max()) * diameter

    @classmethod
    def arm_width(cls, diameter: float) -> float:
        """
        Return the width of an arm of a snowflake of a given size.

        The size is the larger side of the bounding box, as ``Shape.normalised``
        takes it. Two arms lie along the first axis and end in flat caps, so half the
        extent of the snowflake along that axis is the length of an arm, and
        ``ARM_WIDTH`` is a fraction of that.

        :param diameter: The diameter of the snowflake, as a length.
        :returns: The width of an arm, in the same unit.
        """
        base = Snowflake(arm_width=cls.ARM_WIDTH, branch_length=cls.BRANCH_LENGTH)
        min_x, _, max_x, _ = base.build().bounds
        return cls.ARM_WIDTH * 0.5 * (max_x - min_x) * diameter

    def values(self, points: NDArray[np.float64]) -> NDArray[np.float64]:
        """
        Return the coefficient at the given positions.

        :param points: The points, shape ``(n, 2)``.
        :returns: ``a`` at each point, shape ``(n,)``, from 1 to ``contrast``.
        :raises ValueError: If ``points`` does not have shape ``(n, 2)``.
        """
        if points.shape[1:] != (Shape.GDIM,):
            raise ValueError(f"points must have shape (n, 2), got {points.shape}")

        values = np.ones(points.shape[0])
        for shape in self.inclusions:
            min_x, min_y, max_x, max_y = shape.bounds
            near = (
                (points[:, 0] >= min_x - self.REACH)
                & (points[:, 0] <= max_x + self.REACH)
                & (points[:, 1] >= min_y - self.REACH)
                & (points[:, 1] <= max_y + self.REACH)
            )
            indicator = shape.indicator(points[near].T, width=self.INDICATOR_WIDTH)
            values[near] += (self.contrast - 1.0) * indicator
        return values
