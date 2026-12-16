import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from numpy.typing import NDArray

from lights import Lights


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ExactnessCheck:
    """
    The exactness check: the multipole potential equals the direct sum of the lights.

    The identity is ``φ(x) = Σ_i q_i / (4π |x - x_i|)``, the definition of the
    potential, and the multipole method evaluates it to a requested relative precision
    ``eps``. ``run`` draws ``SUBSET`` of the grid points at random and sums over all
    the lights by hand, in numpy and in chunks of ``CHUNK`` points, from the lights and
    their charges as they stand. It then compares the potential the multipole call
    returned at those points with the sum. The charges are positive, so every term is
    positive and a relative error at a point is meaningful. The check fails if the
    multipole call is made at other points than the ones tested, with other charges or
    other lights, or if its output is scaled, for any of these moves the potential at
    a sampled point by more than ``EPS_FACTOR * eps``. It sees only the values at the
    sampled points, so an error confined to a small share of the grid is likely to
    miss all of them, and it does not see how the lights were placed: they are the
    sources of both sides.

    Valid for ``eps`` in the range of ``LaplaceFmm`` and any number of lights up to
    ``Parameters.MAX_LIGHTS`` of the script. Over that range the allowed relative
    error, ``EPS_FACTOR`` times ``eps`` plus the rounding of the direct sum, is at most
    about ``1e-4``, so a scale error of ``1e-3`` fails it, and the rounding term keeps a
    correct call within the allowed error however small ``eps`` is.
    """

    SUBSET: ClassVar[int] = 300
    """The number of grid points where the direct sum is made, a few hundred."""

    CHUNK: ClassVar[int] = 20
    """
    The number of grid points summed at once.

    A chunk makes arrays of ``3 * CHUNK`` times the number of lights, 8 bytes a
    number, which sets the memory of a run.
    """

    EPS_FACTOR: ClassVar[float] = 10.0
    """
    The factor on ``eps`` in the allowed relative error; a heuristic.

    ``eps`` is requested, not proved, and holds over all targets in a norm, so a
    pointwise error can exceed it. Ten is a margin, not derived.
    """

    ROUNDING_TERMS: ClassVar[int] = 8
    """
    The rounding of one term of the sum, in unit roundoffs; 6.5, rounded up to 8.

    To first order: a coordinate difference 1, its square 3, the sum of three squares
    5, the root 3.5, the product with ``4π`` 5.5, the quotient 6.5.
    """

    lights: Lights
    """The lights that were summed by the multipole call."""

    targets: NDArray[np.float64]
    """The points of the multipole call, shape ``(3, m)``."""

    values: NDArray[np.float64]
    """The potential the multipole call returned at the targets, shape ``(m,)``."""

    eps: float
    """The relative precision that was requested of the multipole call."""

    seed: int
    """The seed of the random choice of the points."""

    @dataclass(frozen=True, slots=True, kw_only=True)
    class Result:
        """The outcome of the exactness check."""

        error: float
        """The largest relative difference between the two potentials at a point."""

        allowed: float
        """The largest relative difference that the check allows."""

    def __post_init__(self) -> None:
        """
        Refuse targets and values that do not belong together, or too few of them.

        :raises ValueError: If ``targets`` is not of shape ``(3, m)``, ``values`` is
            not of shape ``(m,)``, or ``m`` is below ``SUBSET``.
        """
        if (
            self.targets.ndim != Lights.TABLE_NDIM
            or self.targets.shape[0] != Lights.GDIM
        ):
            raise ValueError(
                f"targets must have shape (3, m), got {self.targets.shape}"
            )
        count = self.targets.shape[1]
        if self.values.shape != (count,):
            raise ValueError(
                f"values must have shape ({count},), one value per target, got "
                f"{self.values.shape}"
            )
        if count < self.SUBSET:
            raise ValueError(
                f"the check needs at least {self.SUBSET} targets, got {count}"
            )

    @property
    def allowed(self) -> float:
        """
        The largest relative difference of the two potentials at a point.

        It is ``EPS_FACTOR * eps`` plus the rounding of the direct sum. Summing ``n``
        positive terms in any order, each with a relative error of at most ``r`` units
        of the unit roundoff ``u``, has a relative error of at most ``(n - 1 + r) u``
        to first order, and ``u`` is half the machine epsilon (Higham, Accuracy and
        Stability of Numerical Algorithms, 2nd ed., eq. 4.4). The rounding of the
        multipole call itself is of the same order, and is taken to be covered by the
        same term and by ``EPS_FACTOR``.
        """
        unit_roundoff = 0.5 * float(np.finfo(np.float64).eps)
        rounding = (self.lights.count - 1 + self.ROUNDING_TERMS) * unit_roundoff
        return self.EPS_FACTOR * self.eps + rounding

    def run(self) -> Result:
        """
        Sum the lights directly at a random subset of the points and compare.

        :returns: The largest relative difference and the allowed one.
        :raises RuntimeError: If the largest relative difference is not below the
            allowed one; a NaN fails too.
        """
        rng = np.random.default_rng(self.seed)
        chosen = rng.choice(self.targets.shape[1], size=self.SUBSET, replace=False)

        direct = np.empty(self.SUBSET)
        for start in range(0, self.SUBSET, self.CHUNK):
            block = self.targets[:, chosen[start : start + self.CHUNK]]
            offsets = block[:, :, None] - self.lights.points[:, None, :]
            distances = np.sqrt(np.einsum("kij,kij->ij", offsets, offsets))
            direct[start : start + self.CHUNK] = np.sum(
                self.lights.charges / (4.0 * math.pi * distances), axis=1
            )

        # The denominator is the absolute value, so that a sum of negative terms, which
        # PlacementCheck refuses only after this check, cannot make the error negative.
        error = float(np.max(np.abs(self.values[chosen] - direct) / np.abs(direct)))
        allowed = self.allowed
        # Written as a negation, so that a NaN error fails.
        if not error <= allowed:
            raise RuntimeError(
                f"exactness check failed: the multipole potential differs from the "
                f"direct sum by a relative {error:.3e} at the worst of {self.SUBSET} "
                f"points, and the allowed relative difference is {allowed:.3e}"
            )
        return self.Result(error=error, allowed=allowed)
