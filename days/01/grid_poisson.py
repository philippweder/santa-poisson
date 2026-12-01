import logging
import math
import sys
from dataclasses import dataclass
from typing import ClassVar

import jax
import jax.numpy as jnp
import lineax
import numpy as np
from numpy.typing import NDArray

jax.config.update("jax_enable_x64", True)

logger = logging.getLogger(__name__)
"""The logger of this module."""


@dataclass(frozen=True, slots=True, kw_only=True)
class GridPoisson:
    """
    The 5-point finite-difference Poisson problem on the unit square, solved by CG.

    The problem is ``-Δu = f`` with ``u = 0`` on the boundary, on a grid of ``n``
    interior points per direction, spacing ``h = 1/(n+1)`` and nodes ``i h``. The
    matrix ``A`` of the stencil is never formed: lineax applies it to an ``(n, n)``
    array. ``A`` is symmetric with eigenvalues
    ``4 (n+1)^2 (sin^2(i π h / 2) + sin^2(j π h / 2))``, so it is positive definite,
    its smallest eigenvalue is ``smallest_eigenvalue`` and its absolute row sums are
    at most ``abs_row_sum``.

    Precision contract: float64 throughout, with ``jax_enable_x64`` set at the top of
    this module. The counts below assume that XLA keeps the order of the stencil
    sum, which holds without fast-math flags and was observed bit for bit on one
    machine, and that fusing a multiply and an add only removes a rounding. The
    stencil is evaluated as ``((((4 u - a) - b) - c) - d)`` times ``(n+1)^2``, with
    ``a, b, c, d`` the neighbours.

    Stopping tolerance. ``lineax.CG`` stops when every component of the residual
    ``r`` has ``|r_i| <= atol + rtol |b_i|`` and every component of the last step
    ``dy`` has ``|dy_i| <= atol + rtol |y_i|``. The step test carries the same
    ``atol`` in the units of ``u``, and no derivation here covers it. With
    ``stabilise_every=1``, ``r`` is the freshly computed ``b - A y`` of the iterate
    ``y``. That has a floor, from the ``RESIDUAL_ROUNDINGS`` roundings of one
    component: ``|error_i| <= gamma_6 (|b_i| + (|A| |y|)_i)``, with ``gamma`` of
    :meth:`gamma` and ``(|A| |y|)_i <= abs_row_sum ‖y‖∞``. The comparison function
    ``w = x (1 - x) / 2`` has ``A w >= 1`` entrywise (equal except next to the
    boundaries ``y = 0`` and ``y = 1``, where the missing neighbours add
    ``(n+1)^2 w``) and ``A`` has a non-negative inverse, so ``A^-1 1 <= w <= 1/8`` and
    ``‖y‖∞ <= (‖b‖∞ + ‖r‖∞) / 8``, since ``y = A^-1 (b - r)``. To first order in
    ``‖r‖∞ / ‖b‖∞`` the floor is then at most ``gamma_6 (1 + (n+1)^2) ‖b‖∞``. This is
    a worst-case bound on the rounding of the computed residual, so a tolerance below
    it may never be met, and the step limit then raises; it is not a proved limit of
    CG, whose iterate carries its own rounding, and the margin below is a heuristic
    for that. ``stopping_tolerance`` is ``STOP_MARGIN`` times the floor factor, for
    ``rtol`` and for ``atol``. The factor grows like ``h^-2``, so no fixed value
    serves every ``n``. ``atol`` is absolute, in the units of the source, which for
    the indicator of the day has largest value 1. For a source of larger values the
    margin of ``atol`` over the bound shrinks in proportion, where ``b_i`` is zero
    beside large ``y``, and nothing here proves the tolerance reachable then; it was
    reached for the eigenfunction source of the sanity check, whose largest value is
    ``2 π^2``. On fine grids it was not reached for a disc indicator scaled by a
    large factor, and ``solve`` then raises lineax's message about a singular
    operator, which here means an unreachable tolerance. Treat ``solve`` as valid
    only for sources whose largest value is of the order of 1 to 20, a heuristic
    range, not a derived one.
    """

    ROUNDING_UNIT: ClassVar[float] = 0.5 * sys.float_info.epsilon
    """The unit roundoff ``u = 2^-53`` of float64 with round to nearest."""

    RESIDUAL_ROUNDINGS: ClassVar[int] = 6
    """
    The roundings in one computed residual component ``b_i - (A y)_i``.

    Four in the stencil sum (multiplying by 4 is exact), one in the scaling
    by ``(n+1)^2``, which is an exact float, and one in the subtraction from ``b_i``.
    """

    STOP_MARGIN: ClassVar[float] = 32.0
    """
    The factor of the stopping tolerance over the floor of the computed residual.

    A power of two, a heuristic margin of five binary orders that makes the floor
    safely reachable. It is a tolerance multiplier, not a derived factor.
    """

    n: int
    """The number of interior grid points per direction, at least 1."""

    def __post_init__(self) -> None:
        """
        Refuse a grid with no interior point.

        :raises ValueError: If ``n`` is below 1.
        """
        if self.n < 1:
            raise ValueError(f"n must be at least 1, got {self.n}")

    @classmethod
    def gamma(cls, count: int) -> float:
        """
        Return ``count u / (1 - count u)``, the bound on ``count`` roundings.

        Higham, Accuracy and Stability of Numerical Algorithms, 2nd ed., Lemma 3.1:
        a product of ``count`` factors ``1 + t`` with ``|t| <= u`` is within this
        value of 1.

        :param count: The number of roundings, with ``count u < 1``.
        :returns: The bound.
        :raises ValueError: If ``count u`` is not below 1.
        """
        product = count * cls.ROUNDING_UNIT
        if not product < 1.0:
            raise ValueError(f"count * u must be below 1, got {product}")
        return product / (1.0 - product)

    @property
    def spacing(self) -> float:
        """The grid spacing ``h = 1/(n+1)``."""
        return 1.0 / (self.n + 1)

    @property
    def abs_row_sum(self) -> float:
        """The bound ``8 (n+1)^2`` on the absolute row sums of ``A``, met for n >= 3."""
        return 8.0 * (self.n + 1) ** 2

    @property
    def smallest_eigenvalue(self) -> float:
        """
        The smallest eigenvalue of ``A``, ``8 (n+1)^2 sin^2(π h / 2)``.

        Its eigenvector is ``sin(π x) sin(π y)`` on the nodes.
        """
        return self.abs_row_sum * math.sin(0.5 * math.pi * self.spacing) ** 2

    @property
    def stopping_tolerance(self) -> float:
        """
        The value of both ``rtol`` and ``atol`` of the CG stopping test.

        It is ``STOP_MARGIN * gamma_6 * (1 + (n+1)^2)``, the floor factor of the
        computed residual derived in the class docstring, times the margin.
        """
        floor = self.gamma(self.RESIDUAL_ROUNDINGS) * (1.0 + (self.n + 1) ** 2)
        return self.STOP_MARGIN * floor

    def nodes(self) -> NDArray[np.float64]:
        """
        Return the interior nodes.

        :returns: The coordinates, shape ``(2, n, n)``, with entry ``[0, i-1, j-1]``
            equal to ``i h`` and entry ``[1, i-1, j-1]`` equal to ``j h``.
        """
        line = np.arange(1, self.n + 1) * self.spacing
        first, second = np.meshgrid(line, line, indexing="ij")
        return np.stack([first, second])

    def solve(self, source: NDArray[np.float64]) -> NDArray[np.float64]:
        """
        Solve ``A u = f`` by CG for the nodal values of ``source``.

        ``lineax.CG`` runs with ``rtol = atol = stopping_tolerance`` in the max norm,
        which is its default, and ``lineax.linear_solve`` keeps ``throw=True``, so a
        spent step limit raises, as an error that names a singular operator. The limit
        is lineax's own, ``10 n^2`` steps, whereas CG ends within ``n^2`` steps in
        exact arithmetic. Lineax stops quietly at zero on a NaN right-hand side, so a
        non-finite ``source`` is refused here. A non-finite result raises in lineax,
        unless the environment variable ``EQX_ON_ERROR`` is set to ``nan``.

        :param source: The values of ``f`` at the nodes, shape ``(n, n)``.
        :returns: The values of ``u`` at the nodes, shape ``(n, n)``.
        :raises ValueError: If ``source`` does not have shape ``(n, n)`` or is not
            finite.
        :raises RuntimeError: If CG does not reach the tolerance within its step
            limit, or returns a value that is not finite; lineax raises an
            ``EquinoxRuntimeError`` in both cases.
        """
        if source.shape != (self.n, self.n):
            raise ValueError(
                f"source must have shape ({self.n}, {self.n}), got {source.shape}"
            )
        if not np.all(np.isfinite(source)):
            raise ValueError("source must be finite")

        operator = lineax.FunctionLinearOperator(
            self._apply,
            jax.ShapeDtypeStruct((self.n, self.n), jnp.float64),
            tags=(lineax.symmetric_tag, lineax.positive_semidefinite_tag),
        )
        tolerance = self.stopping_tolerance
        solver = lineax.CG(rtol=tolerance, atol=tolerance, stabilise_every=1)
        solution = lineax.linear_solve(
            operator, jnp.asarray(source, dtype=jnp.float64), solver, throw=True
        )
        logger.info("CG took %d steps", solution.stats["num_steps"])
        return np.asarray(solution.value, dtype=np.float64)

    def _apply(self, values: jax.Array) -> jax.Array:
        """
        Apply the 5-point stencil, with zero boundary data, to an ``(n, n)`` array.

        :param values: The nodal values.
        :returns: ``((((4 u - a) - b) - c) - d)`` times ``(n+1)^2`` at every node.
        """
        padded = jnp.pad(values, 1)
        stencil = (
            4.0 * values
            - padded[:-2, 1:-1]
            - padded[2:, 1:-1]
            - padded[1:-1, :-2]
            - padded[1:-1, 2:]
        )
        return float((self.n + 1) ** 2) * stencil
