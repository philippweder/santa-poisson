import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp

from boundary_data import BoundaryData

jax.config.update("jax_enable_x64", True)


@dataclass(frozen=True, slots=True, kw_only=True)
class FestiveStripes(BoundaryData):
    """
    Broad diagonal stripes ``g = (1 + cos(2π s / period)) / 2`` with ``s = n · (x, y)``.

    The unit vector ``n`` makes the angle ``angle`` with the first axis, so the stripes
    run across it. The data is smooth and lies in [0, 1], and it is defined on the
    whole plane, so the walk can read it at any boundary point. Its oscillation is 1.
    """

    period: float = 0.5
    """
    The distance between two stripes of the same colour, in lengths of the word.

    A stroke of a letter is about 0.06 wide when the longer side of the word is 1, so
    a stripe, half a period, is about four strokes wide. A choice for the picture.
    """

    angle: float = math.pi / 4.0
    """The angle of the direction across the stripes with the first axis, in radians."""

    def __post_init__(self) -> None:
        """
        Refuse a period that is not positive, and an angle that is not finite.

        :raises ValueError: If ``period`` is not finite and positive, or ``angle``
            is not finite.
        """
        if not (math.isfinite(self.period) and self.period > 0.0):
            raise ValueError(f"period must be finite and positive, got {self.period}")
        if not math.isfinite(self.angle):
            raise ValueError(f"angle must be finite, got {self.angle}")

    def values(self, points: jax.Array) -> jax.Array:
        """
        Return the stripes at ``points``.

        :param points: The points, shape ``(..., 2)``.
        :returns: The values in [0, 1], shape ``points.shape[:-1]``.
        """
        across = points[..., 0] * math.cos(self.angle) + points[..., 1] * math.sin(
            self.angle
        )
        return 0.5 * (1.0 + jnp.cos(2.0 * math.pi * across / self.period))
