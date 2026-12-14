from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

from boundary_data import BoundaryData
from letter_boundary import LetterBoundary
from walk_on_spheres import WalkOnSpheres

jax.config.update("jax_enable_x64", True)


@dataclass(frozen=True, slots=True, kw_only=True)
class UnitDataCheck:
    """
    The exactness check of day 14: with ``g = 1`` every walk returns 1.

    The solution for ``g = 1`` is 1. Every walk of ``WalkOnSpheres`` stops, or is capped
    and left out, and a walk that stopped returns ``g`` at a boundary point, which is
    exactly 1. So the estimate at a point is the mean of ``m`` numbers that are all
    exactly 1, with ``m`` the number of walks that stopped, at most ``WALKS``, and it
    equals 1 up to the rounding of that mean. An estimator scaled by 1.001, a mean taken
    over the wrong count and a constant added to the result all show here, whatever the
    boundary and the random numbers.

    The sum of ``m`` positive numbers, in any order of summation, is the sum of a tree
    of additions in which each number passes through at most ``m - 1`` of them. Each
    addition multiplies by ``1 + delta`` with ``|delta| <= u``, ``u`` the unit roundoff.
    So the computed sum is ``m (1 + theta)`` with ``|theta| <= gamma``, where
    ``gamma = (m - 1) u / (1 - (m - 1) u)`` and ``(m - 1) u < 1``. The division by ``m``
    adds one rounding, of relative size ``u``. So the estimate differs from 1 by at
    most ``gamma + u (1 + gamma)``, which is ``allowed_error`` with ``m`` replaced by
    its upper bound ``WALKS``. The bound is slack: every partial sum here is a small
    integer, so the sum and the quotient are exact. It is kept because it holds
    without that fact, whatever order a compiler uses. It is far below the scale error
    of 1 in 1000 that the check is there to see, and far below the size 1 of the
    solution, so it excludes the zero function.

    The points are those of the picture, so the check runs the same boundary, the same
    stopping distance and the same cap.
    """

    WALKS: ClassVar[int] = 16
    """
    The walks for each point.

    The data is constant, so the estimate carries no sampling error and a few walks are
    enough. A choice that keeps the check short.
    """

    UNIT_ROUNDOFF: ClassVar[float] = float(np.finfo(np.float64).eps) / 2.0
    """The unit roundoff ``u`` of binary64 with rounding to nearest, ``2⁻⁵³``."""

    LETTERS: ClassVar[str] = "NOEL"
    """The names of the four letters in order, for the message of a failure."""

    @dataclass(frozen=True, slots=True, kw_only=True)
    class UnitData(BoundaryData):
        """The data ``g = 1``, exactly."""

        def values(self, points: jax.Array) -> jax.Array:
            """
            Return 1 at every point.

            :param points: The points, shape ``(..., 2)``.
            :returns: The ones, shape ``points.shape[:-1]``.
            """
            return jnp.ones(points.shape[:-1], dtype=jnp.float64)

    walk: WalkOnSpheres
    """The estimator, as the picture uses it."""

    boundaries: Sequence[LetterBoundary]
    """The boundary of each letter."""

    points: Sequence[NDArray[np.float64]]
    """The points of each letter, each of shape ``(n, 2)``."""

    key: jax.Array
    """The ``jax.random`` key of the check."""

    def __post_init__(self) -> None:
        """
        Refuse a number of point lists that is not the number of boundaries.

        :raises ValueError: If ``boundaries`` and ``points`` differ in length.
        """
        if len(self.boundaries) != len(self.points):
            raise ValueError(
                f"need one list of points for each boundary, got {len(self.points)} "
                f"lists for {len(self.boundaries)} boundaries"
            )

    @property
    def allowed_error(self) -> float:
        """The largest difference from 1 that is accepted, as in the class docstring."""
        growth = (self.WALKS - 1) * self.UNIT_ROUNDOFF
        gamma = growth / (1.0 - growth)
        return gamma + self.UNIT_ROUNDOFF * (1.0 + gamma)

    def run(self) -> float:
        """
        Run the walks with ``g = 1`` at the points of every letter and compare with 1.

        :returns: The largest distance of an estimate from 1.
        :raises RuntimeError: If an estimate differs from 1 by more than
            ``allowed_error``, or is NaN, naming the letter, the point, the measured
            difference and the allowed one.
        """
        worst = 0.0
        keys = jax.random.split(self.key, len(self.boundaries))
        for name, boundary, points, key in zip(
            self.LETTERS, self.boundaries, self.points, keys, strict=True
        ):
            estimate = self.walk.estimate(
                problem=WalkOnSpheres.Problem(boundary=boundary, data=self.UnitData()),
                points=points,
                walks=self.WALKS,
                key=key,
            )
            errors = np.abs(estimate.mean - 1.0)
            # np.max returns NaN when an entry is NaN, so a NaN estimate fails below.
            measured = float(np.max(errors))
            if not measured <= self.allowed_error:
                # argmax returns the first NaN when an entry is NaN.
                where = points[int(np.argmax(errors))]
                raise RuntimeError(
                    f"the estimate for g = 1 is not 1 in the letter {name}, near the "
                    f"point {where}: measured difference {measured:.3e}, allowed "
                    f"{self.allowed_error:.3e}"
                )
            worst = max(worst, measured)
        return worst
