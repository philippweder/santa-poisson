import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import shapely
from numpy.typing import NDArray

from advent.shapes.shape import Shape


@dataclass(frozen=True, slots=True, kw_only=True)
class Obstacle:
    """
    The floor under the tree and what stands on it: four presents and a small tree.

    The floor is the rectangle of half width ``HALF_WIDTH`` and half depth
    ``HALF_DEPTH`` about the origin. A present is a box with a nearly flat top: its
    height times the smoothed indicator of its footprint, so its sides are steep and not
    vertical, and its top is a little under the height. The tree is a cone whose height
    falls linearly with the distance from its centre to zero at its radius. The obstacle
    is the largest of these, and 0 where none stands, up to the tails of the indicators.
    The layout is a design, not a bound: every object is at least 0.24 wide, and
    stays at least ``MIN_FEATURE`` from the rim of the floor and from the other objects.

    The sag. Without the obstacle the blanket is ``u = H - c w``, with ``-Δw = 1`` and
    ``w = 0`` on the rim. Let ``a = HALF_DEPTH``, the radius of the disc about the
    origin that fits in the floor, and ``v = (a² - |x|²) / 4``. Then ``-Δv = 1`` in the
    disc and ``v = 0`` on its circle, where ``w >= 0`` by the maximum principle. So
    ``w - v`` is harmonic in the disc and at least 0 on its circle, hence at least 0
    inside, and ``w(0) >= a² / 4``. The free blanket sags at the middle by at least
    ``c a² / 4`` below the rim, which is what ``sag`` returns.
    """

    AXES: ClassVar[int] = 2
    """The number of coordinates of a point of the floor, ``x`` and ``y``."""

    RANK: ClassVar[int] = 2
    """The number of axes of an array of points, of shape ``(AXES, n)``."""

    HALF_WIDTH: ClassVar[float] = 1.0
    """Half the width of the floor along ``x``."""

    HALF_DEPTH: ClassVar[float] = 0.75
    """Half the depth of the floor along ``y``."""

    PRESENTS: ClassVar[tuple[tuple[float, float, float, float, float], ...]] = (
        (-0.55, 0.25, 0.20, 0.17, 0.40),
        (-0.15, -0.40, 0.20, 0.13, 0.25),
        (0.55, -0.45, 0.15, 0.12, 0.32),
        (-0.70, -0.35, 0.14, 0.13, 0.55),
    )
    """
    The presents as ``(x, y, half width, half depth, height)`` of each box.

    The heights differ, from 0.25 to 0.55, so that the blanket visibly follows each.
    """

    TREE: ClassVar[tuple[float, float, float, float]] = (0.35, 0.10, 0.30, 0.85)
    """The tree as ``(x, y, radius, height)`` of its cone; the tallest object."""

    MIN_FEATURE: ClassVar[float] = 0.13
    """
    The smallest gap between two objects, and between an object and the rim.

    It is a property of the layout above, and ``__post_init__`` refuses a layout whose
    ``clearance`` is below it.
    """

    smoothing: float
    """The width over which a present's indicator changes, in the units of the floor."""

    def __post_init__(self) -> None:
        """
        Refuse a smoothing width that is not finite and positive, and a broken layout.

        The layout is a design, so ``MIN_FEATURE``, which ``solve.py`` sizes its largest
        mesh from, is checked here against ``clearance``: it would drift unseen if the
        presents or the tree were edited.

        :raises ValueError: If ``smoothing`` is not finite and positive, or if
            ``clearance`` is below ``MIN_FEATURE``.
        """
        if not (math.isfinite(self.smoothing) and self.smoothing > 0.0):
            raise ValueError(
                f"smoothing must be finite and positive, got {self.smoothing}"
            )
        if not self.clearance() >= self.MIN_FEATURE:
            raise ValueError(
                f"the layout has a gap of {self.clearance()}, below MIN_FEATURE "
                f"{self.MIN_FEATURE}"
            )

    @classmethod
    def tallest(cls) -> float:
        """
        Return the height of the tallest object.

        :returns: The largest height of a present and of the tree.
        """
        return max(*(present[4] for present in cls.PRESENTS), cls.TREE[3])

    @classmethod
    def sag(cls, load: float) -> float:
        """
        Return a lower bound on how far the free blanket sags at the middle.

        The argument is in the docstring of the class.

        :param load: The weight ``c`` of the snow.
        :returns: The bound ``c a² / 4``, in the units of the height.
        """
        return load * cls.HALF_DEPTH**2 / 4.0

    @classmethod
    def floor(cls) -> Shape:
        """
        Return the floor as a shape.

        :returns: The rectangle of the floor.
        """
        return Shape(
            polygon=shapely.box(
                -cls.HALF_WIDTH, -cls.HALF_DEPTH, cls.HALF_WIDTH, cls.HALF_DEPTH
            )
        )

    @classmethod
    def clearance(cls) -> float:
        """
        Return the smallest gap between two objects, or between an object and the rim.

        The tree is taken as the disc of its radius, the presents as their footprints.

        :returns: The smallest of the distances, in the units of the floor.
        """
        objects = [
            shapely.box(x - a, y - b, x + a, y + b) for x, y, a, b, _ in cls.PRESENTS
        ]
        tree_x, tree_y, radius, _ = cls.TREE
        objects.append(shapely.Point(tree_x, tree_y).buffer(radius, quad_segs=64))
        rim = cls.floor().polygon.exterior
        gaps = [float(shape.distance(rim)) for shape in objects]
        for index, shape in enumerate(objects):
            gaps.extend(float(shape.distance(other)) for other in objects[index + 1 :])
        return min(gaps)

    def height(self, points: NDArray[np.float64]) -> NDArray[np.float64]:
        """
        Return the height of the obstacle at each of ``points``.

        :param points: The coordinates, shape ``(2, n)``.
        :returns: The heights, shape ``(n,)``, in [0, ``tallest``].
        :raises ValueError: If ``points`` does not have shape ``(2, n)``.
        """
        if points.ndim != self.RANK or points.shape[0] != self.AXES:
            raise ValueError(f"points must have shape (2, n), got {points.shape}")

        tree_x, tree_y, radius, tree_height = self.TREE
        distance = np.hypot(points[0] - tree_x, points[1] - tree_y)
        values = tree_height * np.clip(1.0 - distance / radius, 0.0, 1.0)
        for x, y, half_width, half_depth, height in self.PRESENTS:
            footprint = Shape(
                polygon=shapely.box(
                    x - half_width, y - half_depth, x + half_width, y + half_depth
                )
            )
            values = np.maximum(
                values, height * footprint.indicator(points, width=self.smoothing)
            )
        return values
