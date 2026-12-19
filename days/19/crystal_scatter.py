import math
from dataclasses import dataclass
from typing import ClassVar, Self

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class CrystalScatter:
    """
    The places and turns of the snow crystals: random, inside the square, apart.

    Each crystal sits inside a disc of a given radius that holds the whole crystal.
    The discs lie inside the unit square and are at least ``gap`` apart, so no two
    crystals touch, whatever their turns. ``draw`` places them one after another at a
    uniformly random centre and rejects a centre whose disc is too near an earlier
    one; the turns are uniform on ``[0, 2π)``. All draws come from one seeded
    generator, so a seed gives the same scatter on every run.
    """

    MAX_TRIES: ClassVar[int] = 10_000
    """
    The most centres tried for one crystal before ``draw`` gives up; a heuristic.

    Sequential placement of discs jams near 0.55 of the area, above what ``Parameters``
    allows, so no room after this many tries means too many discs, not bad luck.
    """

    AXES: ClassVar[int] = 2
    """The number of coordinates of a centre: the crystals lie in a plane."""

    CENTRES_NDIM: ClassVar[int] = 2
    """The number of axes of the table of centres: coordinates by crystals."""

    MAX_RADIUS: ClassVar[float] = 0.5
    """The largest radius: a disc of the radius 1/2 fills the unit square's width."""

    centres: NDArray[np.float64]
    """The centre of each crystal, shape ``(2, n)``."""

    angles: NDArray[np.float64]
    """The turn of each crystal in radians, shape ``(n,)``."""

    def __post_init__(self) -> None:
        """
        Refuse centres and angles that do not describe the same crystals.

        :raises ValueError: If ``centres`` does not have shape ``(2, n)`` or
            ``angles`` does not have shape ``(n,)``.
        """
        if self.centres.ndim != self.CENTRES_NDIM or self.centres.shape[0] != self.AXES:
            raise ValueError(
                f"centres must have shape ({self.AXES}, n), got {self.centres.shape}"
            )
        if self.angles.shape != (self.centres.shape[1],):
            raise ValueError(
                f"angles must have shape ({self.centres.shape[1]},), got "
                f"{self.angles.shape}"
            )

    @property
    def count(self) -> int:
        """The number of crystals."""
        return self.centres.shape[1]

    @classmethod
    def draw(cls, *, count: int, seed: int, radius: float, gap: float) -> Self:
        """
        Place ``count`` crystals at random.

        :param count: The number of crystals, at least 1.
        :param seed: The seed of the random generator.
        :param radius: The radius of the disc that holds one crystal, in units of the
            side of the square.
        :param gap: The smallest distance between two discs, in the same units.
        :returns: The scatter.
        :raises ValueError: If ``count`` is below 1, ``radius`` is not positive and
            below ``1/2``, or ``gap`` is negative or not finite.
        :raises RuntimeError: If a crystal finds no room in ``MAX_TRIES`` tries.
        """
        if count < 1:
            raise ValueError(f"count must be at least 1, got {count}")
        if not 0.0 < radius < cls.MAX_RADIUS:
            raise ValueError(f"radius must be in (0, {cls.MAX_RADIUS}), got {radius}")
        if not (math.isfinite(gap) and gap >= 0.0):
            raise ValueError(f"gap must be finite and not negative, got {gap}")

        generator = np.random.default_rng(seed)
        centres = np.empty((cls.AXES, count))
        for index in range(count):
            for _ in range(cls.MAX_TRIES):
                candidate = generator.uniform(radius, 1.0 - radius, size=cls.AXES)
                apart = np.hypot(
                    centres[0, :index] - candidate[0], centres[1, :index] - candidate[1]
                )
                if np.all(apart >= 2.0 * radius + gap):
                    centres[:, index] = candidate
                    break
            else:
                raise RuntimeError(
                    f"no room for crystal {index + 1} of {count} after "
                    f"{cls.MAX_TRIES} tries with radius {radius} and gap {gap}: "
                    "use fewer or smaller crystals"
                )
        angles = generator.uniform(0.0, 2.0 * math.pi, size=count)
        return cls(centres=centres, angles=angles)
