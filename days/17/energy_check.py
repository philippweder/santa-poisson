from dataclasses import dataclass
from typing import ClassVar

import dolfinx.fem
import numpy as np
import ufl
from scipy.sparse.linalg import norm as sparse_norm

from poisson_solver import PoissonSolver


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
# housestyle: ignore[dataclass-unvalidated] any solver is legal; the label is a message
class EnergyCheck:
    """
    The energy identity: the energy of the solution equals the work of the source.

    For the Galerkin solution ``u`` of ``∫ A ∇u·∇v = ∫ f v`` the test function
    ``v = u`` is allowed, since ``u = 0`` on the boundary, and gives
    ``∫ A ∇u·∇u = ∫ f u``. ``verify`` assembles both sides afresh from the solution,
    with forms written here, the same expression ``f`` and the quadrature degree of
    the load of ``PoissonSolver``. A load or a coefficient of the solver that is off
    by a factor shifts one side by that factor, which the exactness check of the
    laminate cannot see, since that check has no load. The check cannot see a wrong
    ``A*``: the identity holds for whatever matrix the solver was given, and
    ``LaminateCheck`` owns that.

    The check can fail on a wrong scale, and cannot fail on a right solve, over every
    mesh and contrast ``Parameters`` accepts: the allowed difference is far below
    ``SMALLEST_SCALE_ERROR`` of the work for them, and ``verify`` refuses to run when
    it is not. Over the range of ``Parameters`` the allowed difference stays below
    ``1e-4`` of the work.
    """

    SMALLEST_SCALE_ERROR: ClassVar[float] = 1.0e-3
    """
    The relative scale error the check must be able to see: 0.1 %.

    A policy choice: a load or coefficient off by this factor must fail the check.
    """

    RESOLUTION_MARGIN: ClassVar[float] = 10.0
    """
    The factor between the allowed difference and the scale error the check must see.

    A heuristic: a decade, so that pass and break are separated by more than luck.
    """

    solver: PoissonSolver
    """The solver of the problem, which gives the space, the measure and the factor."""

    label: str
    """The name of the problem, for the message of a failure."""

    @dataclass(frozen=True, slots=True, kw_only=True)
    class Result:
        """The outcome of the energy check."""

        energy: float
        """The integral ``∫ A ∇u·∇u``."""

        work: float
        """The integral ``∫ f u``."""

        allowed: float
        """The largest difference of the two that the rounding of the solve explains."""

    def verify(
        self,
        *,
        coefficient: ufl.core.expr.Expr,
        source: ufl.core.expr.Expr,
        solution: dolfinx.fem.Function,
    ) -> Result:
        """
        Assemble both sides of the identity and compare them.

        The computed vector ``û`` solves ``(K + ΔK) û = b + Δb`` with
        ``‖ΔK‖₂ ≤ c ε ‖K‖₂`` and ``‖Δb‖₂ ≤ c ε ‖b‖₂``, ``c`` the
        ``PoissonSolver.BACKWARD_ERROR_FACTOR`` and ``ε`` the machine epsilon of double
        precision. The difference of the two sides is ``ûᵀ (K û - b)``, up to the
        rounding of the two assemblies, and ``K û - b = Δb - ΔK û``, so it is at most
        ``c ε ‖û‖₂ (‖b‖₂ + ‖K‖₂ ‖û‖₂)``, which is ``2 c ε ‖K‖₂ ‖û‖₂²`` to first
        order since ``‖b‖₂ ≈ ‖K û‖₂``. The unknowns on the boundary are 0, so ``K`` may
        be the whole stiffness matrix, assembled here, whose norm is above that of the
        interior block that the solver factorised. For a symmetric matrix
        ``‖K‖₂ ≤ ‖K‖₁``, which needs no eigenvalue solve. The bound holds for any
        condition number: it is a bound on a residual and not on an error.

        Each side is a sum over the ``n`` triangles, so its rounding is at most
        ``n ε`` times the sum of its absolute terms (Higham,
        doi:10.1137/1.9780898718027, eq. (4.4), with ``ε`` for ``2 u``). The terms of
        the energy are not negative, and those of the work are assembled in absolute
        value here. So
        ``allowed = c ε (2 ‖K‖₁ ‖û‖₂² + n (energy + ∫ |f u|))``, the same ``c`` for
        both parts, which stays a heuristic.

        The allowed difference must also be below ``SMALLEST_SCALE_ERROR`` of the work
        by the ``RESOLUTION_MARGIN``: a bound looser than that would let the scale
        error the check exists for pass.

        :param coefficient: The matrix field ``A``, as given to the solver.
        :param source: The source ``f``, as given to the solver.
        :param solution: The solution of the solver.
        :returns: The two integrals and the allowed difference.
        :raises RuntimeError: If the integrals differ by more than the allowed
            difference, or the allowed difference is not below the smallest scale
            error of the work by the margin.
        """
        space = self.solver.space
        mesh = space.mesh
        measure = self.solver.measure
        trial = ufl.TrialFunction(space)
        test = ufl.TestFunction(space)

        energy = float(
            dolfinx.fem.assemble_scalar(
                dolfinx.fem.form(
                    ufl.inner(coefficient * ufl.grad(solution), ufl.grad(solution))
                    * ufl.dx
                )
            )
        )
        work = float(
            dolfinx.fem.assemble_scalar(
                dolfinx.fem.form(ufl.inner(source, solution) * measure)
            )
        )
        absolute_work = float(
            dolfinx.fem.assemble_scalar(
                dolfinx.fem.form(abs(ufl.inner(source, solution)) * measure)
            )
        )
        stiffness = dolfinx.fem.assemble_matrix(
            dolfinx.fem.form(
                ufl.inner(coefficient * ufl.grad(trial), ufl.grad(test)) * ufl.dx
            )
        ).to_scipy()

        triangles = mesh.topology.index_map(mesh.topology.dim).size_local
        allowed = (
            PoissonSolver.BACKWARD_ERROR_FACTOR
            * PoissonSolver.EPSILON
            * (
                2.0
                * float(sparse_norm(stiffness, 1))
                * float(np.linalg.norm(solution.x.array)) ** 2
                + triangles * (energy + absolute_work)
            )
        )
        # Written as a negation, so that a NaN bound fails too.
        if not self.RESOLUTION_MARGIN * allowed < self.SMALLEST_SCALE_ERROR * abs(work):
            raise RuntimeError(
                f"energy check of the {self.label} problem failed: the allowed "
                f"difference {allowed:.3e} is not below "
                f"{self.SMALLEST_SCALE_ERROR * abs(work) / self.RESOLUTION_MARGIN:.3e},"
                " so it would let a small scale error pass"
            )
        # Written as a negation, so that a NaN energy fails the check.
        if not abs(energy - work) <= allowed:
            raise RuntimeError(
                f"energy check of the {self.label} problem failed: the energy is "
                f"{energy:.9e}, the work of the source is {work:.9e}, and they may "
                f"differ by {allowed:.3e}"
            )
        return self.Result(energy=energy, work=work, allowed=allowed)
