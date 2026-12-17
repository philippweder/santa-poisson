import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True, kw_only=True)
class GarlandSource:
    """
    Three thin glowing garlands across the tree, the heat source of the day.

    Each garland follows the parabola ``y = height + SLOPE x + BEND x²``. The source is
    the sum over the garlands of ``exp(-(d / width)²)``, with ``d`` the vertical
    distance to the parabola divided by ``sqrt(1 + slope²)``, which is the distance to
    it up to terms of second order in ``d``.
    """

    HEIGHTS: ClassVar[tuple[float, ...]] = (-0.24, 0.04, 0.28)
    """The height of each garland on the axis of the tree: one garland per tier."""

    SLOPE: ClassVar[float] = 0.35
    """The slope of each garland on the axis of the tree."""

    BEND: ClassVar[float] = 1.1
    """The coefficient of ``x²``, which makes a garland sag."""

    width: float
    """The distance from a garland at which its glow falls to ``1 / e``."""

    def __post_init__(self) -> None:
        """
        Refuse a width that is not a length.

        :raises ValueError: If ``width`` is not finite and positive.
        """
        if not (math.isfinite(self.width) and self.width > 0.0):
            raise ValueError(f"width must be finite and positive, got {self.width}")

    def __call__(self, points: NDArray[np.float64]) -> NDArray[np.float64]:
        """
        Evaluate the source.

        :param points: The points, shape ``(2, n)`` or ``(3, n)``; a third coordinate is
            not used, so dolfinx can interpolate the source.
        :returns: The source there, shape ``(n,)``.
        """
        x, y = points[0], points[1]
        stretch = np.hypot(1.0, self.SLOPE + 2.0 * self.BEND * x)
        glow = np.zeros_like(x)
        for height in self.HEIGHTS:
            distance = (y - height - self.SLOPE * x - self.BEND * x**2) / stretch
            glow += np.exp(-((distance / self.width) ** 2))
        return glow
