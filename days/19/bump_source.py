import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True, kw_only=True)
class BumpSource:
    """
    The source of the day: one broad Gaussian bump in the middle of the square.

    ``f(x) = exp(-|x - c|^2 / (2 w^2))`` with the centre ``c`` of the unit square and
    the standard deviation ``w``. It is smooth and wide against a coarse cell, and
    the day gives it to the solvers as a Q1 function on the fine grid: its values at
    the fine nodes.
    """

    CENTRE: ClassVar[tuple[float, float]] = (0.5, 0.5)
    """The centre of the bump, the middle of the unit square."""

    width: float = 0.2
    """The standard deviation ``w`` of the bump, in units of the side of the square."""

    def __post_init__(self) -> None:
        """
        Refuse a width that is not finite and positive.

        :raises ValueError: If ``width`` is not finite and positive.
        """
        if not (math.isfinite(self.width) and self.width > 0.0):
            raise ValueError(f"width must be finite and positive, got {self.width}")

    def nodal(self, *, cells: int) -> NDArray[np.float64]:
        """
        Return the values of the source at the nodes of the fine grid.

        :param cells: The number of fine cells along a side of the square.
        :returns: The values, shape ``((cells + 1) ** 2,)``, the first axis fastest.
        :raises ValueError: If ``cells`` is below 1.
        """
        if cells < 1:
            raise ValueError(f"cells must be at least 1, got {cells}")
        axis = np.linspace(0.0, 1.0, cells + 1)
        x, y = np.meshgrid(axis, axis)
        distance_squared = (x - self.CENTRE[0]) ** 2 + (y - self.CENTRE[1]) ** 2
        return np.exp(-distance_squared / (2.0 * self.width**2)).ravel()
