import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class LampSource:
    """
    The source ``f``: a smooth glow of one lamp, a Gaussian about its centre.

    ``f = exp(-|x - centre|² / (2 width²))``. It is smooth and wide against a coarse
    square, so the coarse load ``∫ f φ`` is dominated by the structure of the basis
    functions and not by the resolution of ``f``. Both the solver and the checks take
    ``f`` from here at the fine nodes, as a fine P1 function, so that the load of the
    two routes is the same integral of the same function.
    """

    centre: tuple[float, float] = (0.5, 0.5)
    """The position of the lamp."""

    width: float = 0.25
    """The standard deviation of the glow, in units of the side of the unit square."""

    def __post_init__(self) -> None:
        """
        Refuse a centre or a width that gives no glow.

        :raises ValueError: If a coordinate of ``centre`` is not finite, or ``width`` is
            not finite and positive.
        """
        if not all(math.isfinite(coordinate) for coordinate in self.centre):
            raise ValueError(f"centre must be finite, got {self.centre}")
        if not (math.isfinite(self.width) and self.width > 0.0):
            raise ValueError(f"width must be finite and positive, got {self.width}")

    def values(self, points: NDArray[np.float64]) -> NDArray[np.float64]:
        """
        Return ``f`` at the given positions.

        :param points: The points, shape ``(n, 2)``.
        :returns: ``f`` at each point, shape ``(n,)``.
        """
        offset = points - np.asarray(self.centre)
        return np.exp(-np.sum(offset**2, axis=1) / (2.0 * self.width**2))
