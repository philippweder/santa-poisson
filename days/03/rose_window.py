from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from numpy.typing import NDArray

from arched_window import ArchedWindow


@dataclass(frozen=True, slots=True, kw_only=True)
class RoseWindow:
    """
    The design of the glass: a rose in the arch and two lancets below it.

    The window is the normalised ``ArchedWindow``, height 1 and centred at the origin.
    The rose is a ring of petals round a small centre, at the centre of the arch. Below
    it, two lancets stand beside a middle band. Petals and lancets get the lowest
    conductivity, the centre and the band the middle one, and the rest of the glass the
    highest. The lengths below are in heights of the window; they are a design, not
    bounds.
    """

    AXES: ClassVar[int] = 2
    """The number of coordinates of a point of the window, ``x`` and ``y``."""

    PETALS: ClassVar[int] = 6
    """The number of petals of the rose."""

    PETAL_WIDTH: ClassVar[float] = 0.2
    """A petal is where ``cos(PETALS θ)`` exceeds this: about 44 % of each turn."""

    CENTRE_RADIUS: ClassVar[float] = 0.06
    """The radius of the centre of the rose."""

    ROSE_RADIUS: ClassVar[float] = 0.27
    """The outer radius of the petals."""

    LANCET_OFFSET: ClassVar[float] = 0.15
    """The distance of each lancet's axis from the axis of the window."""

    LANCET_HALF_WIDTH: ClassVar[float] = 0.06
    """Half the width of a lancet."""

    BAND_HALF_WIDTH: ClassVar[float] = 0.05
    """Half the width of the middle band between the lancets."""

    LANCET_TOP: ClassVar[float] = -0.05
    """The height of the top of the lancets and of the band."""

    LANCET_BOTTOM: ClassVar[float] = -0.42
    """The height of the bottom of the lancets and of the band."""

    low: float
    """The conductivity of the petals and the lancets."""

    middle: float
    """The conductivity of the centre of the rose and of the band."""

    high: float
    """The conductivity of the rest of the glass."""

    def __post_init__(self) -> None:
        """
        Refuse conductivities that are not positive and increasing.

        :raises ValueError: If ``0 < low < middle < high`` does not hold.
        """
        if not 0.0 < self.low < self.middle < self.high:
            raise ValueError(
                "need 0 < low < middle < high, got "
                f"{self.low}, {self.middle}, {self.high}"
            )

    def conductivity(self, points: NDArray[np.float64]) -> NDArray[np.float64]:
        """
        Return the conductivity of the glass at each of ``points``.

        :param points: The coordinates, shape ``(2, n)``.
        :returns: The conductivities, shape ``(n,)``.
        :raises ValueError: If ``points`` does not have two rows.
        """
        if points.ndim != self.AXES or points.shape[0] != self.AXES:
            raise ValueError(f"points must have shape (2, n), got {points.shape}")

        x = points[0]
        y = points[1] - (0.5 - ArchedWindow.ARCH_RADIUS)
        radius = np.hypot(x, y)
        angle = np.arctan2(y, x)
        petal = (
            (radius > self.CENTRE_RADIUS)
            & (radius < self.ROSE_RADIUS)
            & (np.cos(self.PETALS * angle) > self.PETAL_WIDTH)
        )
        tall = (points[1] < self.LANCET_TOP) & (points[1] > self.LANCET_BOTTOM)
        lancet = tall & (
            np.abs(np.abs(x) - self.LANCET_OFFSET) < self.LANCET_HALF_WIDTH
        )
        band = tall & (np.abs(x) < self.BAND_HALF_WIDTH)

        values = np.full(x.shape, self.high)
        values[petal | lancet] = self.low
        values[(radius <= self.CENTRE_RADIUS) | band] = self.middle
        return values
