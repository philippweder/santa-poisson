from dataclasses import dataclass
from enum import Enum
from typing import ClassVar

import jax

jax.config.update("jax_enable_x64", True)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class VCycleStage:
    """
    One stage of a V-cycle: what the video shows after a step of the cycle.

    Every array is on the grid of interior points of its level, so a stage holds the
    values at the points ``i h`` with ``h = 2**-level`` and the iterate on the finest
    level. Equality is identity: the generated ``__eq__`` of a dataclass on arrays is
    ambiguous.
    """

    class Kind(Enum):
        """What the cycle has just done."""

        START = "start"
        """The cycle has not begun; the values are the residual of the iterate."""

        PRE_SMOOTHED = "pre-smoothed"
        """Pre-smoothing is done on the level; the values are the residual there."""

        COARSE_SOLVED = "coarse-solved"
        """The direct solve on the coarsest level; the values are its solution."""

        POST_SMOOTHED = "post-smoothed"
        """
        The correction is prolonged to the level and post-smoothing is done; the
        values are the iterate of the level, which is the correction for a level
        below the finest and the error itself on the finest.
        """

    NDIM: ClassVar[int] = 2
    """The number of axes of an array of values."""

    kind: Kind
    """What the cycle has just done."""

    level: int
    """The level the cycle works on, at least 1; level 1 is the coarsest."""

    values: jax.Array
    """The correction or the residual of the level, on its interior grid."""

    iterate: jax.Array
    """
    The iterate of the finest level, which is the error ``e`` in the video.

    It does not change while the cycle works on the coarser levels.
    """

    def __post_init__(self) -> None:
        """
        Refuse a level below 1 and values that are not the grid of that level.

        :raises ValueError: If ``level`` is below 1, or ``values`` is not square of
            side ``2**level - 1``, or ``iterate`` is not square with an odd side.
        """
        if self.level < 1:
            raise ValueError(f"level must be at least 1, got {self.level}")
        size = 2**self.level - 1
        if self.values.shape != (size, size):
            raise ValueError(
                f"values must have shape {(size, size)} on level {self.level}, "
                f"got {self.values.shape}"
            )
        fine = self.iterate.shape
        if len(fine) != self.NDIM or fine[0] != fine[1] or fine[0] % 2 != 1:
            raise ValueError(
                f"iterate must be square with an odd side, got shape {fine}"
            )
