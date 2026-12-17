import math
from dataclasses import dataclass
from typing import ClassVar

import ufl


@dataclass(frozen=True, slots=True, kw_only=True)
class BumpSource:
    """
    The festive source of the day: one broad Gaussian bump in the middle of the sweater.

    ``f(x) = exp(-|x - c|^2 / (2 w^2))`` with the centre ``c`` of the unit square and
    the standard deviation ``w``. It is smooth and positive, and wide against a period
    of the coefficient, so the homogenised problem is a good model of the fine one.
    """

    CENTRE: ClassVar[tuple[float, float]] = (0.5, 0.5)
    """The centre of the bump, the middle of the unit square."""

    width: float = 0.2
    """The standard deviation ``w`` of the bump, in units of the side of the sweater."""

    def __post_init__(self) -> None:
        """
        Refuse a width that is not finite and positive.

        :raises ValueError: If ``width`` is not finite and positive.
        """
        if not (math.isfinite(self.width) and self.width > 0.0):
            raise ValueError(f"width must be finite and positive, got {self.width}")

    def expression(self, x: ufl.SpatialCoordinate) -> ufl.core.expr.Expr:
        """
        Return the source as an expression of the coordinates.

        :param x: The spatial coordinate of the mesh.
        :returns: The expression ``f(x)``.
        """
        distance_squared = (x[0] - self.CENTRE[0]) ** 2 + (x[1] - self.CENTRE[1]) ** 2
        return ufl.exp(-distance_squared / (2.0 * self.width**2))
