import math
import sys
from dataclasses import dataclass
from typing import ClassVar

import jax
import jax.numpy as jnp
import numpy as np

from multigrid_solver import MultigridSolver

jax.config.update("jax_enable_x64", True)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
# housestyle: ignore[dataclass-unvalidated] any solver is legal; it was validated
class SineModeCheck:
    """
    The exactness and scale check: the solver finds the known discrete sine modes.

    Identity. On the grid of the unit square with ``h = 1 / (n + 1)`` and zero outside,
    ``v_kl(x_i, y_j) = sin(k π x_i) sin(l π y_j)`` with ``x_i = i h`` satisfies
    ``A_h v_kl = λ_kl v_kl`` exactly, for ``λ_kl = (4 / h²)(sin²(k π h / 2) +
    sin²(l π h / 2))``. Along one axis, ``sin(a + b) + sin(a - b) = 2 sin(a) cos(b)``
    with ``a = k π x_i`` and ``b = k π h``, so
    ``2 sin(a) - sin(a + b) - sin(a - b) = 2 sin(a) (1 - cos(b))``, which is
    ``4 sin(a) sin²(b / 2)``.
    At the ends, ``x_0 = 0`` and ``x_(n+1) = 1`` give ``sin(0) = sin(k π) = 0``, the
    zero that ``A_h`` assumes outside. The two axes add. The identity is exact in the
    real numbers, and ``verify`` uses it only through ``λ_kl``, which it computes here
    from the formula, apart from the solver, using ``h = 1 / (n + 1)``.

    The check solves ``A_h u = λ_kl v_kl`` for ``(k, l)`` equal to ``(1, 1)``,
    ``(3, 2)`` and ``(n, n)`` from ``u = 0`` until the computed residual satisfies
    ``||r|| <= STOP_TOLERANCE ||f||``, with ``f = λ_kl v_kl``, and compares ``u`` with
    ``v_kl``. A solver that is exact up to rounding returns ``v_kl``. A scale error
    of the operator, which the solver then feels in both its residual and its smoother,
    returns ``v_kl`` over that scale, which is how the check sees a scale that a
    homogeneous problem hides. The modes cover the smoothest, a mixed and the roughest
    function the grid holds, so the smoother and the coarse levels each carry some.

    Derivation of the allowed error. With ``r = f - A_h u`` the exact residual,
    ``A_h v = f`` gives ``u - v = -A_h⁻¹ r``, and ``A_h`` is symmetric with smallest
    eigenvalue ``λ_11``, so ``||u - v|| <= ||r|| / λ_11``. The computed residual
    ``r_c`` differs from ``r`` by the rounding of the stencil. Each component is a sum
    of five terms evaluated in order with four additions, so by the bound for a
    recursive sum, Higham, Accuracy and Stability of Numerical Algorithms, 2nd ed.,
    eq. (4.4), its error is at most ``gamma_4`` times the sum of the absolute terms,
    where ``gamma_4 = 4 u / (1 - 4 u)`` and ``u`` is the unit roundoff. The
    multiplications by ``4`` and by ``1 / h²``, a power of two, add none. The sum of
    the absolute terms has the norm at most ``8 ||u||``, and
    ``||u|| ≈ ||v|| = ||f|| / λ_kl``. To first order, then,
    ``||r|| <= (τ + floor_kl) ||f||``, with the stopping tolerance ``τ`` and the
    rounding floor of the residual ``floor_kl = 8 gamma_4 / (h² λ_kl)``. So

    ``||u - v|| / ||v|| <= (τ + floor_kl) λ_kl / λ_11``,

    which is ``τ λ_kl / λ_11`` plus ``8 gamma_4 / (h² λ_11)``, of the order of
    ``ε λ_nn / λ_11``. The allowed error is ``SLACK`` times that. ``SLACK`` is 2 as
    a heuristic: the derivation drops terms of second order in the rounding and the
    rounding of the samples ``v_kl`` and ``f``. The latter is amplified by up to
    ``1 + λ_kl / λ_11`` in the error, and is still well below the terms kept; 2 is a
    round margin over all of them.

    Two guards keep the bound meaningful. ``floor_kl`` must not exceed ``τ``: it is a
    worst case, and above ``τ`` the stopping test may lie below the rounding floor of
    the residual and never be met. And the allowed error must stay below
    ``SMALLEST_SCALE_ERROR / (1 + SMALLEST_SCALE_ERROR)``, the relative error of a
    solution over a scale of ``1 + SMALLEST_SCALE_ERROR``: a bound at or above it
    would let the break of the ticket, an operator times 1.001, pass.

    Range. The two guards hold, and the check can fail on a wrong solver and cannot
    fail on a right one, for 6 to 10 levels. Below 6 levels the snowflake of the video
    is too coarse and the parameters refuse it. Above 10 the allowed error of the
    roughest mode exceeds the guard: it grows like ``4**levels``, and one more level
    leaves no ``τ`` that satisfies both. ``Parameters`` refuses values outside that
    range. The cycle cap must allow the solves to reach ``τ``, for the sweep counts
    1 to 4 that ``Parameters`` accepts.

    Precision contract: ``float64``; ``τ`` and the guards assume it.
    """

    STOP_TOLERANCE: ClassVar[float] = 1e-9
    """
    The relative residual ``τ`` at which each solve of the check stops.

    It exceeds the rounding floor of the smoothest mode, the largest, and keeps the
    bound of the roughest below the scale break, for 6 to 10 levels: see the class.
    """

    SLACK: ClassVar[float] = 2.0
    """
    The factor of the allowed error over the first-order bound; a heuristic.

    A round margin over the terms that the derivation in the class docstring drops.
    """

    SMALLEST_SCALE_ERROR: ClassVar[float] = 1e-3
    """
    The relative scale error of the operator that the check must be able to see.

    A policy choice, the break of the ticket: an operator scaled by ``1 + 1e-3``
    returns ``v / (1 + 1e-3)``, with the relative error ``1e-3 / (1 + 1e-3)``.
    """

    ROUNDINGS: ClassVar[int] = 4
    """The additions in the stencil sum of one component, five terms in order."""

    NORM_OF_TERMS: ClassVar[float] = 8.0
    """
    The factor in ``||4|u| + (the four shifts of |u|)||_2 <= 8 ||u||_2``.

    The vector of the centre terms has norm ``4 ||u||`` and each of the four shifts
    at most ``||u||``, which the zero rim only reduces.
    """

    solver: MultigridSolver
    """The solver of the video."""

    @dataclass(frozen=True, slots=True, kw_only=True)
    class Result:
        """The outcome of the check for one mode."""

        k: int
        """The frequency along ``x``."""

        m: int
        """The frequency along ``y``."""

        error: float
        """The relative error ``||u - v|| / ||v||`` in the grid ``l2`` norm."""

        allowed: float
        """The largest relative error that the derivation allows."""

        cycles: int
        """The number of V-cycles that the solve took."""

        def __post_init__(self) -> None:
            """
            Refuse an allowed error that is not positive.

            :raises ValueError: If ``allowed`` is not positive; a NaN is refused too.
            """
            if not self.allowed > 0.0:
                raise ValueError(f"allowed must be positive, got {self.allowed}")

    def verify(self) -> list[Result]:
        """
        Solve for the three modes and compare each solution with its mode.

        :returns: The result for each mode, in the order ``(1, 1)``, ``(3, 2)``,
            ``(n, n)``.
        :raises RuntimeError: If the stopping tolerance lies below the rounding floor
            of the residual of a mode, if an allowed error is not below the smallest
            scale error, if a solve does not reach its tolerance in the cycle cap, or
            if an error exceeds its allowed one; a NaN fails each.
        """
        grid = self.solver.finest
        count = grid.size
        spacing = 1.0 / (count + 1)
        axis = spacing * np.arange(1, count + 1, dtype=np.float64)
        lowest = self._eigenvalue(spacing, 1, 1)
        unit_roundoff = 0.5 * sys.float_info.epsilon
        gamma = self.ROUNDINGS * unit_roundoff / (1.0 - self.ROUNDINGS * unit_roundoff)

        results: list[SineModeCheck.Result] = []
        for k, m in ((1, 1), (3, 2), (count, count)):
            eigenvalue = self._eigenvalue(spacing, k, m)
            mode = np.outer(np.sin(k * np.pi * axis), np.sin(m * np.pi * axis))

            floor = self.NORM_OF_TERMS * gamma / (spacing**2 * eigenvalue)
            # Written as a negation, so that a NaN floor fails the check.
            if not floor <= self.STOP_TOLERANCE:
                raise RuntimeError(
                    f"sine mode check failed for ({k}, {m}): the rounding floor "
                    f"{floor:.3e} of the residual is above the stopping tolerance "
                    f"{self.STOP_TOLERANCE:.3e}, which may never be reached"
                )
            allowed = self.SLACK * (self.STOP_TOLERANCE + floor) * eigenvalue / lowest
            smallest = self.SMALLEST_SCALE_ERROR / (1.0 + self.SMALLEST_SCALE_ERROR)
            if not allowed < smallest:
                raise RuntimeError(
                    f"sine mode check failed for ({k}, {m}): the allowed error "
                    f"{allowed:.3e} is not below {smallest:.3e}, the error of an "
                    "operator scaled by 1.001, so it could not see that scale"
                )

            try:
                solution = self.solver.solve(
                    grid.zero_values,
                    jnp.asarray(eigenvalue * mode),
                    rtol=self.STOP_TOLERANCE,
                )
            except RuntimeError as cap_reached:
                # The solver's message names neither this check nor the mode.
                raise RuntimeError(
                    f"sine mode check failed for ({k}, {m}): {cap_reached}"
                ) from cap_reached
            difference = np.asarray(solution.iterate) - mode
            error = float(np.linalg.norm(difference) / np.linalg.norm(mode))
            if not error <= allowed:
                raise RuntimeError(
                    f"sine mode check failed for ({k}, {m}): the relative error is "
                    f"{error:.3e}, the allowed error is {allowed:.3e}"
                )
            results.append(
                self.Result(
                    k=k, m=m, error=error, allowed=allowed, cycles=solution.cycles
                )
            )
        return results

    @staticmethod
    def _eigenvalue(spacing: float, k: int, m: int) -> float:
        """
        Return ``λ_km = (4 / h²)(sin²(k π h / 2) + sin²(m π h / 2))``.

        :param spacing: The grid spacing ``h``.
        :param k: The frequency along ``x``.
        :param m: The frequency along ``y``.
        :returns: The eigenvalue of ``A_h`` for the mode ``sin(k π x) sin(m π y)``.
        """
        arc = 0.5 * math.pi * spacing
        return 4.0 / spacing**2 * (math.sin(k * arc) ** 2 + math.sin(m * arc) ** 2)
