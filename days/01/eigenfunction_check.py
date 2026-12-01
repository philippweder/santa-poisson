import logging
import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from grid_poisson import GridPoisson

logger = logging.getLogger(__name__)
"""The logger of this module."""


@dataclass(frozen=True, slots=True, kw_only=True)
# housestyle: ignore[dataclass-unvalidated] any grid is legal; it validates itself
class EigenfunctionCheck:
    """
    The sanity check of the day: a discrete eigenfunction is solved exactly.

    For ``f = 2 π^2 sin(π x) sin(π y)`` the nodal vector ``sin(π x) sin(π y)`` is the
    eigenvector of the stencil matrix ``A`` of the smallest eigenvalue ``lam``, so the
    discrete solution is exactly ``f / lam``. The check solves this on the grid and
    with the solver of the day and compares nodal values in the max norm.

    The allowed difference is derived for the returned ``y``, with ``u = f / lam`` the
    exact solution, ``e = y - u``, ``r = b - A y`` and ``N = n^2`` unknowns:

    1. ``A e = -r + d`` with ``d = b - A u``, the defect of the stored data.
    2. ``‖e‖∞ <= ‖e‖_2 <= ‖A e‖_2 / lam <= sqrt(N) ‖A e‖∞ / lam``, as ``A`` is
       symmetric with smallest eigenvalue ``lam``. Here ``sqrt(N) = n``.
    3. At exit the computed residual has ``‖r‖∞ <= atol + rtol ‖b‖∞``, and the exact
       one differs by at most ``gamma_6 s``, with ``s = ‖b‖∞ + abs_row_sum ‖u‖∞``
       (the floor of :attr:`GridPoisson.stopping_tolerance`, with ``y`` near ``u``).
    4. ``d`` is the rounding of the data: the nodes, the sines and their product,
       ``2 π^2`` and ``lam``. Each moves ``b`` and ``u`` by an absolute error of a few
       ``u`` times their largest value, and ``A`` makes the move of ``u`` count
       ``abs_row_sum`` times. That is budgeted as ``gamma_q s``, with ``q`` the
       roundings counted in ``DATA_ROUNDINGS``, a heuristic.

    So the allowed value is ``n (atol + rtol ‖b‖∞ + gamma_m s) / lam``, with
    ``m = GridPoisson.RESIDUAL_ROUNDINGS + DATA_ROUNDINGS``: the sum of the two
    rounding terms ``gamma_6 s`` and ``gamma_q s`` is at most ``gamma_m s``
    (Higham, Accuracy and Stability of Numerical Algorithms, 2nd ed., Lemma 3.3). It
    bounds the forward error from the residual through the conditioning ``1 / lam``.

    The bound is far above the measured difference. The step from the 2-norm to the
    max norm costs at most a factor ``n``, and most of the rest is that the
    eigenvector is solved in a step or two of CG, which stops with a residual far
    below the stopping tolerance that the bound assumes. So the check does not
    exercise a long iteration or the point where the stopping test stops CG. It
    detects gross errors of the stencil or its scaling, and a wrong wiring of the
    operator, except a swap of the two axes, because the eigenfunction is symmetric
    in ``x`` and ``y``. The allowed value grows like ``n^3 u``, so for a grid of some
    hundreds of points per direction it no longer sees an error of the order of the
    discretisation error ``h^2``.
    """

    DATA_ROUNDINGS: ClassVar[int] = 64
    """
    The roundings budgeted for the rounded data, step 4 above.

    A heuristic multiplier: the nodes, sines, ``2 π^2``, ``lam`` and the division add
    a few roundings each, not counted exactly. A power of two above a few dozen.
    """

    grid: GridPoisson
    """The grid, with its solver, that the day uses."""

    def allowed(self, *, source_max: float, solution_max: float) -> float:
        """
        Return the largest max-norm difference the check accepts.

        :param source_max: The value ``‖b‖∞`` of the source.
        :param solution_max: The value ``‖u‖∞`` of the exact discrete solution.
        :returns: ``n (atol + rtol ‖b‖∞ + gamma_m s) / lam`` of the class docstring.
        """
        grid = self.grid
        tolerance = grid.stopping_tolerance
        scale = source_max + grid.abs_row_sum * solution_max
        rounding = GridPoisson.gamma(
            GridPoisson.RESIDUAL_ROUNDINGS + self.DATA_ROUNDINGS
        )
        residual = tolerance * (1.0 + source_max) + rounding * scale
        return grid.n * residual / grid.smallest_eigenvalue

    def verify(self) -> float:
        """
        Solve the eigenfunction problem and compare it with the exact solution.

        :returns: The maximum nodal difference, which is within the allowed one.
        :raises RuntimeError: If the difference is above the allowed value or is NaN,
            naming both.
        """
        grid = self.grid
        x, y = grid.nodes()
        source = 2.0 * math.pi**2 * np.sin(math.pi * x) * np.sin(math.pi * y)
        exact = source / grid.smallest_eigenvalue

        measured = float(np.max(np.abs(grid.solve(source) - exact)))
        allowed = self.allowed(
            source_max=float(np.max(np.abs(source))),
            solution_max=float(np.max(np.abs(exact))),
        )
        if not measured <= allowed:
            raise RuntimeError(
                f"sanity check failed: measured {measured:.3e}, allowed {allowed:.3e}"
            )
        logger.info("sanity check passed: %.3e <= %.3e", measured, allowed)
        return measured
