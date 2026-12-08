import math
from dataclasses import dataclass
from typing import ClassVar

import dolfinx.fem
import numpy as np
import ufl
from scipy.sparse.linalg import norm as sparse_norm

from sipg_solver import SipgSolver


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
# housestyle: ignore[dataclass-unvalidated] any solver and source are legal
class ScaleCheck:
    """
    The scale check: the discrete solution conserves the total heat made by the source.

    Test the scheme with ``v = 1``. The nodal basis of discontinuous P1 sums to 1 on
    every cell, so the vector of ones holds the constant function, a discrete test
    function. Its jump and gradient vanish, so every interior facet term of
    ``a(u_h, 1)`` is 0, and so is the volume term ``∫ κ ∇u_h·∇1``. What is left is the
    boundary integral
    ``∫_∂Ω (-κ ∇u_h·n + gamma κ / h u_h) ds``, and ``l(1) = ∫ f dx`` for the datum
    ``g = 0``. So the discrete solution satisfies

        ``∫_∂Ω (-κ ∇u_h·n + gamma κ / h u_h) ds = ∫_Ω f dx``.

    ``verify`` assembles the left side afresh from the solution, with forms written
    here and not taken from the solver, and the right side from the source. A load or a
    bilinear form that is off by a factor shifts one side by that factor, which the
    exactness check cannot see: its problem has no load. The check does not see the
    weights ``ω`` either, since the identity holds whatever they are.
    """

    SMALLEST_SCALE_ERROR: ClassVar[float] = 1.0e-3
    """
    The relative scale error the check must be able to see: 0.1 %.

    A policy choice: a load or operator off by this factor must fail the check, so the
    allowed relative error is refused if it is not below it.
    """

    solver: SipgSolver
    """The solver of the picture."""

    @dataclass(frozen=True, slots=True, kw_only=True)
    class Result:
        """The outcome of the scale check."""

        flux: float
        """The boundary integral of the solution."""

        heat: float
        """The integral of the source."""

        allowed: float
        """The largest difference of the two that the rounding of the solve explains."""

    def verify(
        self, *, source: ufl.core.expr.Expr, solution: SipgSolver.Solution
    ) -> Result:
        """
        Assemble both sides of the identity and compare them.

        The computed vector ``û`` solves ``(A + ΔA) û = b + Δb`` with
        ``‖ΔA‖₂ ≤ c ε ‖A‖₂`` and ``‖Δb‖₂ ≤ c ε ‖b‖₂``, ``c`` the
        ``SipgSolver.BACKWARD_ERROR_FACTOR`` and ``ε`` the machine epsilon of double
        precision. The vector ``1`` of the coefficients of ``v = 1`` gives
        ``1ᵀ A û`` for the left side and ``1ᵀ b`` for the right, so their difference
        is ``1ᵀ (Δb - ΔA û)``, of size at most
        ``√n c ε (‖b‖₂ + ‖A‖₂ ‖û‖₂) ≤ 2 √n c ε ‖A‖₂ ‖û‖₂``, with ``n`` degrees of
        freedom, to first order, since ``‖b‖₂ ≈ ‖A û‖₂``. The norm of ``A`` is
        replaced by the bound ``‖A‖₂ ≤ √(‖A‖₁ ‖A‖∞)``, which needs no eigenvalue
        solve. So ``allowed = 2 √n c ε √(‖A‖₁ ‖A‖∞) ‖û‖₂``. The assembly of the two
        sides afresh adds roundings of the same order, absorbed in ``c``, which stays a
        heuristic. The bound is a bound on a residual, not on an error, so it needs no
        condition number.

        The allowed difference must also be below ``SMALLEST_SCALE_ERROR`` times the
        integral of ``f``: a bound looser than that would let the scale error the check
        exists for pass.

        :param source: The source ``f``, as given to the solver.
        :param solution: The solution of the picture.
        :returns: The two integrals and the allowed difference.
        :raises RuntimeError: If the integrals differ by more than the allowed
            difference, or the allowed difference is not below the smallest scale error
            times the integral of ``f``.
        """
        mesh = self.solver.space.mesh
        normal = ufl.FacetNormal(mesh)
        diameter = ufl.CellDiameter(mesh)
        kappa = self.solver.kappa
        flux = float(
            dolfinx.fem.assemble_scalar(
                dolfinx.fem.form(
                    (
                        -ufl.inner(kappa * ufl.grad(solution.function), normal)
                        + SipgSolver.PENALTY * kappa / diameter * solution.function
                    )
                    * ufl.ds
                )
            )
        )
        heat = float(dolfinx.fem.assemble_scalar(dolfinx.fem.form(source * ufl.dx)))

        matrix = solution.matrix
        matrix_norm = math.sqrt(sparse_norm(matrix, 1) * sparse_norm(matrix, np.inf))
        values = solution.function.x.array
        allowed = (
            2.0
            * math.sqrt(values.size)
            * SipgSolver.BACKWARD_ERROR_FACTOR
            * float(np.finfo(np.float64).eps)
            * matrix_norm
            * float(np.linalg.norm(values))
        )
        # Written as a negation, so that a NaN bound fails too.
        if not allowed < self.SMALLEST_SCALE_ERROR * abs(heat):
            raise RuntimeError(
                f"scale check failed: the allowed difference {allowed:.3e} is not "
                f"below {self.SMALLEST_SCALE_ERROR:g} of the integral {heat:.3e} of "
                "the source, so it would let a small scale error pass"
            )
        # Written as a negation, so that a NaN flux fails the check.
        if not abs(flux - heat) <= allowed:
            raise RuntimeError(
                f"scale check failed: the boundary integral is {flux:.6e}, the "
                f"integral of the source is {heat:.6e}, and they may differ by "
                f"{allowed:.3e}"
            )
        return self.Result(flux=flux, heat=heat, allowed=allowed)
