import math
from dataclasses import dataclass
from typing import ClassVar

import cutfemx
import dolfinx
import numpy as np
import scipy.sparse
import scipy.sparse.linalg
import ufl
from dolfinx import fem
from numpy.typing import NDArray

from cut_solver import CutSolver


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
# housestyle: ignore[dataclass-unvalidated] any solver is legal
class CutCheck:
    """
    The two checks of the cut solver: exactness for affine data, and the scale.

    The exactness check solves ``-Δu = 0`` with the affine datum
    ``g(x, y) = OFFSET + SLOPE_X x + SLOPE_Y y``. The discrete solution is ``g`` at
    every active degree of freedom. For the hat function ``φ`` of an active dof,
    the Nitsche terms of the right-hand side cancel those of the matrix applied to
    ``g``, and what is left is ``∫ ∇g · ∇φ - ∫ ∂n g φ`` over the discrete domain and
    its boundary. That is zero by the divergence theorem, because ``Δg = 0``, the
    boundary of the discrete domain is the zero contour alone (``CutDomain.PAD_CELLS``),
    and the quadrature of the pieces of the cut cells is exact (``QUADRATURE_ORDER``).
    The ghost penalty adds nothing, since ``∇g`` is constant and its jump is zero. P1
    holds ``g``, so the error of the solve is rounding error alone.

    The scale check tests the discrete equations with ``v = 1``. Let ``Γ`` be the zero
    contour, ``gamma`` the Nitsche penalty and ``h`` the cell diameter. For a
    homogeneous datum the equations summed over the active dofs read
    ``∫_Γ (-∂n u_h + gamma / h u_h) ds = ∫ f dx`` over the discrete domain: the hat
    functions of the active dofs sum to 1 on every active cell, the gradient of 1 is
    zero, and so the ghost penalty on facets between active cells is zero too. The
    check assembles both sides afresh, by forms written here and not by the solver,
    so a result or a load of the wrong scale fails it. The exactness check cannot see
    a source of the wrong scale, which is zero there, nor a whole system scaled alike,
    the matrix and the datum terms together, whose solution is unchanged.

    Neither check tests the ghost penalty: it vanishes in both identities, whatever its
    weight. The same gap is stated in ``environments/smoke/cut_order.py`` of its own
    order check. A quadrature rule of degree 1 in place of 2 passes both as well. The
    one thing the checks see of the penalty is observed, not argued: with the
    weight zero, the matrix of the picture loses positivity and the exactness check
    refuses it. A weight that keeps the matrix positive passes, ten for instance.
    """

    OFFSET: ClassVar[float] = 1.0
    """The value of the datum at the origin."""

    SLOPE_X: ClassVar[float] = 2.0
    """The slope of the datum along the first axis."""

    SLOPE_Y: ClassVar[float] = -3.0
    """The slope of the datum along the second axis."""

    BACKWARD_ERROR_FACTOR: ClassVar[float] = 10.0
    """
    The factor ``c`` in the backward errors ``‖ΔA‖ ≤ c ε ‖A‖``, ``‖Δb‖ ≤ c ε ‖b‖``.

    A heuristic, as in ``days/04/patch_test.py``: LU errors follow factors denser than
    ``A``, and 10 is a round margin with no bound behind it. It absorbs assembly too.
    """

    solver: CutSolver
    """The solver, on the cut domain of the picture."""

    @dataclass(frozen=True, slots=True, kw_only=True)
    class Result:
        """The outcome of a check."""

        measured: float
        """The error: the largest nodal error, or the gap between the two sides."""

        allowed: float
        """The largest error the rounding of the solve explains."""

    def exactness(self) -> Result:
        """
        Solve with the affine datum and no source, and bound the nodal error.

        The allowed error comes from the perturbation argument for a linear system.
        Let ``ε`` be the machine epsilon of double precision, ``A`` the matrix that was
        factorised and ``u`` its exact solution, which is ``g`` at the ``m`` active
        degrees of freedom and zero at the others, whose rows are identity rows. The
        computed solution solves a system whose matrix and right-hand side carry
        rounding errors of relative size ``c ε``, with ``c`` the
        ``BACKWARD_ERROR_FACTOR``. To first order the error ``e`` then satisfies
        ``‖e‖₂ ≤ c ε κ₂(A) ‖u‖₂``, the factor 2 of the two perturbations being part of
        ``c``, and the largest nodal error is at most ``‖e‖₂``.
        With ``‖u‖₂ ≤ √m ‖g‖∞``, ``allowed = c ε κ₂(A) √m ‖g‖∞``, where ``‖g‖∞`` is
        taken over the active dofs. The matrix is symmetric, so ``κ₂(A)`` is the ratio
        of the largest to the smallest eigenvalue in magnitude, which Lanczos iteration
        finds to far more digits than this bound needs. A direct solver has no
        stopping tolerance to add.

        :returns: The largest nodal error over the active dofs and the allowed error.
        :raises RuntimeError: If the smallest-magnitude eigenvalue of the matrix is not
            positive, so that the matrix is singular or its eigenvalue nearest zero is
            negative, or if the allowed error is not below ``‖g‖∞``, so that the check
            does not exclude the zero function, whose nodal error is ``‖g‖∞``.
        """
        domain = self.solver.domain
        zero = fem.Constant(domain.mesh, dolfinx.default_scalar_type(0.0))
        solution = self.solver.solve(
            source=zero, datum=self._datum(ufl.SpatialCoordinate(domain.mesh))
        )

        active = solution.active_dofs
        exact = self._datum(domain.space.tabulate_dof_coordinates().T)[active]
        error = float(np.max(np.abs(solution.function.x.array[active] - exact)))

        largest, smallest = self._extreme_eigenvalues(solution.matrix)
        # Written as a negation, so that a NaN eigenvalue fails too.
        if not smallest > 0.0:
            raise RuntimeError(
                "exactness check failed: the matrix has a smallest-magnitude "
                f"eigenvalue that is not positive, {smallest:.3e}"
            )
        datum_norm = float(np.max(np.abs(exact)))
        allowed = (
            self.BACKWARD_ERROR_FACTOR
            * float(np.finfo(np.float64).eps)
            * (largest / smallest)
            * math.sqrt(active.size)
            * datum_norm
        )
        # The zero function has nodal error ``datum_norm``, so a bound at or above it
        # does not exclude it. Written as a negation, so that a NaN bound fails too.
        if not allowed < datum_norm:
            raise RuntimeError(
                f"exactness check failed: the allowed error {allowed:.3e} is not "
                f"below the size {datum_norm:.3e} of the datum, so it does not "
                "exclude the zero function; the condition number of the matrix is "
                f"{largest / smallest:.3e}"
            )
        return self.Result(measured=error, allowed=allowed)

    def scale(
        self, *, solved: CutSolver.Solution, source: ufl.core.expr.Expr
    ) -> Result:
        """
        Compare the two sides of the identity of the test function ``v = 1``.

        The identity holds for the discrete solution ``u_h`` of a homogeneous datum
        and the right-hand side ``f``: the integral over the zero contour of
        ``-∂n u_h + gamma / h u_h`` equals the integral of ``f`` over the discrete
        domain. Both sides are assembled here from the arguments.

        Let ``A`` and ``b`` be the matrix and the load that were factorised, ``x`` the
        computed vector, ``r = A x - b`` and ``e`` the vector of ones at the ``m``
        active dofs. In exact integration the difference of the two sides is
        ``eᵀ r``, which is the identity written for the discrete equations: the
        equations of the inactive dofs read ``x_i = 0`` and add nothing. The computed
        vector solves ``(A + ΔA) x = b + Δb`` with ``‖ΔA‖ ≤ c ε ‖A‖`` and
        ``‖Δb‖ ≤ c ε ‖b‖``, ``c`` the ``BACKWARD_ERROR_FACTOR``, so
        ``‖r‖₂ ≤ c ε (‖A‖₂ ‖x‖₂ + ‖b‖₂)`` and ``|eᵀ r| ≤ ‖e‖₂ ‖r‖₂`` with
        ``‖e‖₂ = √m``. The norm ``‖A‖₂`` is bounded by ``√(‖A‖₁ ‖A‖∞)``. The two sides
        are also sums of rounded terms, over the ``k`` active cells and a few terms
        per cell, so each carries at most ``c ε k S`` of rounding error, with ``S`` the
        sum of the absolute values of its terms, assembled here too. The bound on a
        recursive sum is eq. (4.4) of Higham, Accuracy and Stability of Numerical
        Algorithms, 2nd ed. So
        ``allowed = c ε (√m (‖A‖₂ ‖x‖₂ + ‖b‖₂) + k S)``, with ``S`` that of both sides
        together. It holds for any condition number: it is a residual, not an error.

        The bound is built from the matrix, the load and the vector of the solver. A
        load or a form that the solver scales by a factor ``s`` changes the product
        ``‖A‖₂ ‖x‖₂`` and the norm ``‖b‖₂`` by at most the factor ``s``, so the bound
        does not grow with the error it is meant to see, beyond that factor.

        :param solved: The result of the solve of the problem with a homogeneous datum.
        :param source: The right-hand side ``f`` that the solve used.
        :returns: The absolute gap between the two sides and the allowed gap.
        :raises RuntimeError: If the allowed gap is not below the size of the integral
            of ``f``, so that the check does not exclude the zero function, whose gap
            is that size.
        """
        domain = self.solver.domain
        normal = cutfemx.normal(domain.level_set)
        size = ufl.CellDiameter(domain.mesh)
        u_h = solved.function
        gamma = CutSolver.NITSCHE_PENALTY
        flux = ufl.dot(ufl.grad(u_h), normal)

        boundary = domain.boundary_measure
        inside = domain.domain_measure
        left = self._assemble((-flux + gamma / size * u_h) * boundary)
        right = self._assemble(source * inside)
        terms = self._assemble(
            (abs(flux) + gamma / size * abs(u_h)) * boundary
        ) + self._assemble(abs(source) * inside)

        eps = float(np.finfo(np.float64).eps)
        norm_matrix = math.sqrt(
            scipy.sparse.linalg.norm(solved.matrix, 1)
            * scipy.sparse.linalg.norm(solved.matrix, np.inf)
        )
        residual = norm_matrix * float(np.linalg.norm(u_h.x.array)) + float(
            np.linalg.norm(solved.load)
        )
        allowed = (
            self.BACKWARD_ERROR_FACTOR
            * eps
            * (
                math.sqrt(solved.active_dofs.size) * residual
                + solved.active_cells.size * terms
            )
        )
        # The zero function gives the gap ``|right|``, so a bound at or above it does
        # not exclude it. Written as a negation, so that a NaN bound fails too.
        if not allowed < abs(right):
            raise RuntimeError(
                f"scale check failed: the allowed gap {allowed:.3e} is not below the "
                f"size {abs(right):.3e} of the integral of the source, so it does not "
                "exclude the zero function"
            )
        return self.Result(measured=abs(left - right), allowed=allowed)

    @staticmethod
    def _assemble(integral: ufl.Form) -> float:
        """
        Assemble a scalar form that has cut integrals.

        :param integral: The form, of rank 0.
        :returns: Its value.
        """
        return float(cutfemx.fem.assemble_scalar(cutfemx.fem.form(integral)))

    @staticmethod
    def _extreme_eigenvalues(system: scipy.sparse.csr_matrix) -> tuple[float, float]:
        """
        Find the extreme eigenvalues of a symmetric matrix by magnitude.

        :param system: The matrix.
        :returns: The magnitude of the largest eigenvalue, and the signed eigenvalue
            nearest zero.
        """
        largest = scipy.sparse.linalg.eigsh(
            system, k=1, which="LM", return_eigenvectors=False
        )
        # Shift-invert about 0 finds the smallest-magnitude eigenvalue, which plain
        # Lanczos finds slowly.
        smallest = scipy.sparse.linalg.eigsh(
            system, k=1, sigma=0.0, which="LM", return_eigenvectors=False
        )
        return abs(float(largest[0])), float(smallest[0])

    @classmethod
    def _datum(
        cls, x: NDArray[np.float64] | ufl.core.expr.Expr
    ) -> NDArray[np.float64] | ufl.core.expr.Expr:
        """
        Evaluate the affine datum, at points or as a UFL expression.

        :param x: The points, shape ``(3, n)``, or the spatial coordinate of a mesh.
        :returns: The values, shape ``(n,)``, or the expression.
        """
        return cls.OFFSET + cls.SLOPE_X * x[0] + cls.SLOPE_Y * x[1]
