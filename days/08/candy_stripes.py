import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True, kw_only=True)
class CandyStripes:
    """
    The diagonal stripes of a candy cane, alternating white and red.

    The stripes are the level sets of ``s = (x + y) / √2``, so they run at 45° to the
    axes and ``width`` is their physical width, measured across them. Stripe number
    ``⌊s / width⌋`` is white if it is even and red if it is odd, so the stripe that
    holds the origin is white. The stripes carry a coefficient ``κ``: ``white`` on the
    white ones and ``red`` on the red ones.
    """

    AXES: ClassVar[int] = 2
    """The number of coordinates of a point of the cane, ``x`` and ``y``."""

    TABLE_NDIM: ClassVar[int] = 2
    """The number of axes of an array of points: a table of coordinates."""

    width: float
    """The width of a stripe, in the length units of the cane."""

    white: float
    """The coefficient on the white stripes."""

    red: float
    """The coefficient on the red stripes."""

    def __post_init__(self) -> None:
        """
        Refuse a width or a coefficient that is not finite and positive.

        :raises ValueError: If ``width``, ``white`` or ``red`` is not finite and
            positive.
        """
        for name, value in (
            ("width", self.width),
            ("white", self.white),
            ("red", self.red),
        ):
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(f"{name} must be finite and positive, got {value}")

    def is_red(self, points: NDArray[np.float64]) -> NDArray[np.bool_]:
        """
        Tell which of ``points`` lie on a red stripe.

        A point on the border of two stripes belongs to the one the floor in the
        definition picks; a cell midpoint is on a border only by accident, and both
        choices are legal then.

        :param points: The coordinates, shape ``(2, n)``; further rows are ignored.
        :returns: One flag per point, true where the stripe is red.
        :raises ValueError: If ``points`` is not a table with at least two rows.
        """
        if points.ndim != self.TABLE_NDIM or points.shape[0] < self.AXES:
            raise ValueError(
                f"points must have shape (2, n) or more rows, got {points.shape}"
            )

        across = (points[0] + points[1]) / math.sqrt(2.0)
        return np.floor(across / self.width).astype(np.int64) % 2 == 1

    def kappa(self, points: NDArray[np.float64]) -> NDArray[np.float64]:
        """
        Return the coefficient at each of ``points``.

        :param points: The coordinates, shape ``(2, n)``; further rows are ignored.
        :returns: ``red`` where the stripe is red and ``white`` elsewhere, shape
            ``(n,)``.
        """
        return np.where(self.is_red(points), self.red, self.white)
