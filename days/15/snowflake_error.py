from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import shapely
from numpy.typing import NDArray

from advent.shapes.snowflake import Snowflake
from grid_level import GridLevel


@dataclass(frozen=True, slots=True, kw_only=True)
class SnowflakeError:
    """
    The starting error of the video: a snowflake with a checkerboard inside.

    The value at the interior point ``(x_i, y_j)`` of the finest grid is the indicator
    of the snowflake, 1 inside and 0 outside, times ``1 + CHECKER_AMPLITUDE`` where
    ``i + j`` is even and ``1 - CHECKER_AMPLITUDE`` where it is odd. The snowflake is
    ``Snowflake().build()`` scaled to ``SIZE_FRACTION`` of the side of the square and
    moved to its centre, so that it keeps a margin to the rim. The checkerboard is the
    roughest function the grid holds, which the smoother removes first; the flake
    itself is smooth over many cells and is left to the coarse levels.
    """

    SIZE_FRACTION: ClassVar[float] = 0.9
    """The larger side of the snowflake, as a fraction of the side of the square."""

    CENTRE: ClassVar[float] = 0.5
    """The coordinate of the centre of the square along each axis."""

    CHECKER_AMPLITUDE: ClassVar[float] = 0.2
    """The relative size of the checkerboard inside the flake; a picture choice."""

    levels: int
    """The number of grids; the error lives on the finest, level ``levels``."""

    def __post_init__(self) -> None:
        """
        Refuse fewer than one level.

        :raises ValueError: If ``levels`` is below 1.
        """
        if self.levels < 1:
            raise ValueError(f"levels must be at least 1, got {self.levels}")

    def sample(self) -> NDArray[np.float64]:
        """
        Sample the error at the interior points of the finest grid.

        :returns: The values, shape ``(n, n)`` with ``n = 2**levels - 1``, the first
            index along ``x``.
        """
        flake = (
            Snowflake()
            .build()
            .scaled(self.SIZE_FRACTION)
            .translated(dx=self.CENTRE, dy=self.CENTRE)
        )
        axis = GridLevel(level=self.levels).coordinates
        x, y = np.meshgrid(axis, axis, indexing="ij")
        inside = shapely.contains_xy(flake.polygon, x, y)
        parity = (np.arange(axis.size)[:, None] + np.arange(axis.size)[None, :]) % 2
        checker = 1.0 + self.CHECKER_AMPLITUDE * (1.0 - 2.0 * parity)
        return np.where(inside, checker, 0.0)
