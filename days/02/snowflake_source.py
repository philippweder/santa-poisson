import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from numpy.typing import NDArray

from advent.shapes.snowflake import Snowflake


@dataclass(frozen=True, slots=True, kw_only=True)
class SnowflakeSource:
    """
    The source of day 02: a snowflake in the middle of the periodic unit cell.

    The snowflake is ``Snowflake().build()`` scaled so that its larger side is
    ``SIZE_FRACTION`` of the cell and moved to the centre ``(1/2, 1/2)``. It keeps a
    margin of ``(1 - SIZE_FRACTION) / 2`` to the cell edges on its larger side, so it
    does not merge with its periodic neighbours.
    """

    SIZE_FRACTION: ClassVar[float] = 0.6
    """The larger side of the snowflake, as a fraction of the side of the cell."""

    CENTRE: ClassVar[float] = 0.5
    """The coordinate of the centre of the cell along each axis."""

    n: int
    """The number of grid points along each axis."""

    smoothing: float
    """The width of the transition of the indicator, in grid spacings."""

    def __post_init__(self) -> None:
        """
        Refuse a grid without points and a width that is not positive.

        :raises ValueError: If ``n`` is not positive, or ``smoothing`` is not finite
            and positive.
        """
        if self.n < 1:
            raise ValueError(f"n must be positive, got {self.n}")
        if not (math.isfinite(self.smoothing) and self.smoothing > 0.0):
            raise ValueError(
                f"smoothing must be finite and positive, got {self.smoothing}"
            )

    def sample(self) -> NDArray[np.float64]:
        """
        Sample the smoothed indicator of the snowflake at the points ``(i / n, j / n)``.

        :returns: The values, shape ``(n, n)``, the first index along ``x``, in [0, 1].
        """
        snowflake = (
            Snowflake()
            .build()
            .scaled(self.SIZE_FRACTION)
            .translated(dx=self.CENTRE, dy=self.CENTRE)
        )
        coordinate = np.arange(self.n) / self.n
        points = np.stack(np.meshgrid(coordinate, coordinate, indexing="ij"))
        return snowflake.indicator(points, width=self.smoothing / self.n)
