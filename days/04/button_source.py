import math
from dataclasses import dataclass
from itertools import pairwise
from typing import ClassVar, Self

import numpy as np
import ufl
from numpy.typing import NDArray

from advent.shapes.shape import Shape
from advent.shapes.snowman import Snowman


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ButtonSource:
    """
    The heat source of the snowman's three buttons: a sum of Gaussian bumps.

    Each bump is ``exp(-|x - p|^2 / (2 width^2))`` with peak value 1 at its button
    ``p``. The buttons sit on the vertical axis of the middle ball.
    """

    OFFSETS: ClassVar[tuple[float, float, float]] = (-0.5, 0.0, 0.5)
    """The height of each button over the centre of the middle ball, in its radii."""

    positions: NDArray[np.float64]
    """The button centres, shape ``(3, 2)``, in the coordinates of the shape."""

    width: float
    """The standard deviation of every bump, in coordinate units."""

    def __post_init__(self) -> None:
        """
        Check the positions and the width.

        :raises ValueError: If ``positions`` does not have shape ``(3, 2)`` or holds a
            value that is not finite, or ``width`` is not finite and positive.
        """
        if self.positions.shape != (len(self.OFFSETS), 2):
            raise ValueError(
                f"positions must have shape ({len(self.OFFSETS)}, 2), "
                f"got {self.positions.shape}"
            )
        if not np.all(np.isfinite(self.positions)):
            raise ValueError("positions must be finite")
        if not (math.isfinite(self.width) and self.width > 0.0):
            raise ValueError(f"width must be finite and positive, got {self.width}")

    @classmethod
    def on_snowman(cls, snowman: Snowman, shape: Shape, *, width: float) -> Self:
        """
        Place the three buttons on the middle ball.

        The centres and radii of the discs repeat the formulas of ``Snowman.build``,
        in the frame before it normalises its result. The map from that frame to the
        frame of ``shape`` is a shift and one scale for both axes, so it is fixed by the
        vertical extent of the discs and the vertical extent of ``shape``.

        :param snowman: The snowman.
        :param shape: The shape ``snowman.build()`` returned.
        :param width: The standard deviation of every bump, in the frame of ``shape``.
        :returns: The source.
        :raises ValueError: If ``width`` is refused, or a button is not inside
            ``shape``. A drift of the formulas that moves a button out of the region is
            caught; one that keeps the buttons inside is not, and neither is a region
            that ``snowman`` did not build.
        """
        radii = (1.0, snowman.middle_ratio, snowman.head_ratio)
        centres = [0.0]
        for below, above in pairwise(radii):
            centres.append(centres[-1] + (below + above) * (1.0 - snowman.overlap))
        low = min(c - r for c, r in zip(centres, radii, strict=True))
        high = max(c + r for c, r in zip(centres, radii, strict=True))

        min_x, min_y, max_x, max_y = shape.bounds
        scale = (max_y - min_y) / (high - low)
        axis = 0.5 * (min_x + max_x)
        positions = np.array(
            [
                [axis, min_y + (centres[1] + offset * radii[1] - low) * scale]
                for offset in cls.OFFSETS
            ]
        )

        inside = shape.signed_distance(positions.T) < 0.0
        if not np.all(inside):
            raise ValueError(
                f"buttons at {positions.tolist()} are not inside the snowman; "
                "Snowman.build may no longer match the formulas of this module"
            )
        return cls(positions=positions, width=width)

    def expression(self, x: ufl.core.expr.Expr) -> ufl.core.expr.Expr:
        """
        Return the source as a UFL expression.

        :param x: The spatial coordinate, ``ufl.SpatialCoordinate(mesh)``.
        :returns: The sum of the three bumps.
        """
        bumps = [
            ufl.exp(
                -((x[0] - float(px)) ** 2 + (x[1] - float(py)) ** 2)
                / (2.0 * self.width**2)
            )
            for px, py in self.positions
        ]
        return sum(bumps[1:], start=bumps[0])
