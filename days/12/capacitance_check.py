import math
from dataclasses import dataclass
from typing import ClassVar

import bempp_cl.api

from charge_solver import ChargeSolver


@dataclass(frozen=True, slots=True, kw_only=True)
class CapacitanceCheck:
    """
    The check that the solver gives the capacitance of the unit sphere, ``4π``.

    A sphere of radius 1 at potential 1 carries the uniform density ``sigma = 1``:
    with the kernel ``1 / (4π |x - y|)`` a uniform shell of radius ``R`` has the
    potential ``sigma R`` at its surface, and the total charge is ``4π``. The solver
    is run on the spheres of bempp-cl for three edge lengths ``h``, ``h / 2`` and
    ``h / 4``. These meshes are inscribed polyhedra, so the charges ``Q_1, Q_2, Q_3``
    miss ``4π`` by an error that shrinks with ``h``, and the coarse ones alone miss
    it by more than the bound. The error is taken as ``C h^p``, which gives the order
    fitted to the three charges, ``p = log2((Q_1 - Q_2) / (Q_2 - Q_3))``, and the
    extrapolated charge ``Q_3 + (Q_3 - Q_2) / (2^p - 1)``. The meshes are
    unstructured, so the edge lengths halve only nominally, and ``p`` is a fitted
    number, not a proved one; the bound is a heuristic that allows for it. A solver
    or a load scaled by ``s`` scales every charge, the extrapolated one included, by
    ``s``, so the error of the extrapolated charge is about ``s - 1`` of ``4π`` plus its
    own error. On the meshes of this day that sum is above the bound for
    ``s = 1.001``; this is an observation, not a proof for every ``s``.
    """

    EXACT_CAPACITANCE: ClassVar[float] = 4.0 * math.pi
    """The capacitance of the unit sphere, in the units of ``ChargeSolver``."""

    RELATIVE_BOUND: ClassVar[float] = 5e-4
    """
    The largest relative distance of the extrapolated charge from ``4π``.

    A heuristic, not derived: half of the scale error ``1e-3`` that the check must
    catch, and above the extrapolation error seen on the meshes of this day.
    """

    coarse_size: float = 0.3
    """The edge length ``h`` of the coarsest sphere; the others are ``h`` over 2, 4."""

    @dataclass(frozen=True, slots=True, kw_only=True)
    class Result:
        """The outcome of the check."""

        charges: tuple[float, float, float]
        """The charge on the spheres, coarse to fine."""

        order: float
        """
        The exponent ``p`` fitted to the three charges and the nominal edge lengths.
        """

        extrapolated: float
        """The charge extrapolated to edge length 0."""

        error: float
        """The distance from the extrapolated charge to ``4π``."""

        allowed: float
        """The largest distance that the check allows."""

    def __post_init__(self) -> None:
        """
        Refuse a coarse size that is not finite and positive.

        :raises ValueError: If ``coarse_size`` is not finite and positive.
        """
        if not (math.isfinite(self.coarse_size) and self.coarse_size > 0.0):
            raise ValueError(
                f"coarse_size must be finite and positive, got {self.coarse_size}"
            )

    @property
    def sizes(self) -> tuple[float, float, float]:
        """The edge lengths of the three spheres, coarse to fine."""
        return (self.coarse_size, self.coarse_size / 2.0, self.coarse_size / 4.0)

    def run(self) -> Result:
        """
        Solve on the three spheres, extrapolate and compare with ``4π``.

        :returns: The charges, the fitted order, the extrapolated charge, its
            distance from ``4π`` and the allowed distance.
        :raises RuntimeError: If the charges do not approach a limit at a positive
            order, which is when ``(Q_1 - Q_2) / (Q_2 - Q_3)`` is not above 1, or if
            the extrapolated charge is farther from ``4π`` than allowed.
        """
        first, second, third = (
            ChargeSolver(grid=bempp_cl.api.shapes.sphere(h=size)).solve().charge
            for size in self.sizes
        )
        ratio = (first - second) / (second - third)
        # Written as a negation, so that a NaN ratio fails. A ratio of 1 or less is a
        # non-positive order, where 2^p - 1 is zero or the charges do not converge.
        if not ratio > 1.0:
            raise RuntimeError(
                "capacitance check failed: the charges "
                f"{first:.6e}, {second:.6e}, {third:.6e} do not converge at a "
                f"positive order, the ratio of their differences is {ratio:.3e}, "
                "it must be above 1"
            )
        order = math.log2(ratio)
        extrapolated = third + (third - second) / (ratio - 1.0)
        error = abs(extrapolated - self.EXACT_CAPACITANCE)
        allowed = self.RELATIVE_BOUND * self.EXACT_CAPACITANCE
        if not error <= allowed:
            raise RuntimeError(
                f"capacitance check failed: the extrapolated charge {extrapolated:.6e} "
                f"is {error:.3e} from 4π = {self.EXACT_CAPACITANCE:.6e}, the allowed "
                f"distance is {allowed:.3e}"
            )
        return self.Result(
            charges=(first, second, third),
            order=order,
            extrapolated=extrapolated,
            error=error,
            allowed=allowed,
        )
