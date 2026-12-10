import sys
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import ufl
from scipy.sparse.linalg import eigsh

from annulus import Annulus
from garland import Garland
from isogeometric_solver import IsogeometricSolver


@dataclass(frozen=True, slots=True, kw_only=True)
class SanityCheck:
    """
    The two checks that a wrong wreath must fail before its figure is written.

    Exactness: with the datum 1 on the whole boundary, the solver returns the constant
    1 up to rounding. Scale: the solution of the garland problem has an L² error
    against the exact solution that falls at the order of the quadratic elements over
    several refinements and is small at the resolution of the picture. The first
    check never uses the garland datum, so it cannot see a wrong scale of it; the
    second one is made to. Each check raises ``RuntimeError`` naming the measured and
    the allowed value.

    What neither check can see: the problem has no source term, so a stiffness form
    that is scaled by a moderate positive factor has the same solution, and both
    checks stay green (the allowed error of the first one moves with the factor, as
    the boundary rows are not scaled). Also unseen are a geometry that is only a
    nodal interpolant of the annulus (the case that ``IsogeometricSolver.on``
    corrects) and a quadrature of degree 2 or 3, which move the error by less than
    ``MAX_RELATIVE_ERROR``, and the zero values on the inner circle, which the
    extension of the garland has already. The scale check is also tuned to the
    default mesh: a coarser mesh, or more waves, leaves a larger error at the picture
    and stops the run with ``RuntimeError``.

    Precision contract: float64 throughout, and the bounds below are heuristic in
    the one factor each names, with no fast-math flag set by this day. The assembly
    kernels of tIGArx are compiled with fast-math, which licenses reassociation, so
    a result is reproducible within the bounds and not to the last bit.
    """

    EPSILON: ClassVar[float] = sys.float_info.epsilon
    """The machine epsilon of float64, the unit that the exactness bound is made of."""

    BACKWARD_ERROR_FACTOR: ClassVar[float] = 10.0
    """
    The factor ``c`` in the backward errors ``‖ΔA‖ ≤ c ε ‖A‖`` and ``‖Δb‖ ≤ c ε ‖b‖``.

    A heuristic, chosen and not derived: fill-in, the fast-math assembly kernels and
    the rounding of the projected boundary values are absorbed in it.
    """

    LEVELS: ClassVar[int] = 4
    """
    The meshes of the convergence study: the picture's and ``LEVELS - 1`` coarser ones.

    Each is half as fine as the next, and the order is fitted over all of them.
    """

    MIN_ORDER: ClassVar[float] = 2.5
    """
    The smallest observed order of the L² error that the check accepts.

    The expected order is 3, the degree of the elements plus 1. The margin of one half
    is a heuristic: it allows coarse meshes and stays above the order 2 of linear ones.
    """

    MAX_RELATIVE_ERROR: ClassVar[float] = 2e-4
    """
    The largest relative L² error at the resolution of the picture.

    A solution or a datum scaled by 1.001 is off by 1e-3 of the norm, exactly. The
    bound is a fifth of that, a heuristic: the scaled solution fails it.
    """

    annulus: Annulus
    """The annulus at the resolution of the picture."""

    garland: Garland
    """The problem, with its extension and exact solution."""

    @dataclass(frozen=True, slots=True, kw_only=True)
    class Result:
        """The outcome of one check."""

        measured: float
        """The measured value."""

        allowed: float
        """The largest measured value that the check accepts, or the smallest."""

    def __post_init__(self) -> None:
        """
        Refuse an annulus and a garland of different rings, and one that cannot coarsen.

        :raises ValueError: If the radii differ, or the element counts cannot be halved
            ``LEVELS - 1`` times.
        """
        if (self.annulus.inner_radius, self.annulus.outer_radius) != (
            self.garland.inner_radius,
            self.garland.outer_radius,
        ):
            raise ValueError("the annulus and the garland have different radii")
        self.annulus.coarsened(self.LEVELS - 1)

    def check_exactness(self) -> Result:
        """
        Solve with the datum 1 on the whole boundary and compare with the constant 1.

        The constant is in the space: the weight function is ``W = Σ w_i N_i``, so the
        weighted control values ``d_i = w_i`` give ``u = W / W = 1``. The projection
        of the datum 1 onto the space is the constant itself, since it lies in the
        space and the mass matrix is nonsingular, so every boundary control value is
        ``w_i``. A constant has zero gradient, so it satisfies the discrete equations
        of the free control values. They have one solution: the stiffness form is
        positive definite on the functions with zero boundary control values, which
        are continuous and, for open knot vectors, have zero trace on every side of
        the parameter square, so a function whose gradient vanishes is 0. The discrete
        solution is therefore the constant 1 up to rounding.

        The measured value is the largest ``|u_h - 1|`` at the nodes of the Lagrange
        element. The weighted solution and the weight function are piecewise
        quadratic, so ``u_h`` is 1 on an element exactly when the two agree at its
        nodes. The allowed value follows day 04. The computed control values solve
        ``(A + ΔA) x = b + Δb`` with ``‖ΔA‖ ≤ c ε ‖A‖`` and ``‖Δb‖ ≤ c ε ‖b‖``, ``c``
        being ``BACKWARD_ERROR_FACTOR`` and ``ε`` the machine epsilon, ``A`` the
        exactly assembled matrix and ``d = w`` the exact solution, so the rounding of
        the assembly counts in ``ΔA``. To first order ``δd = A⁻¹ (Δb - ΔA d)``, so
        ``‖δd‖₂ ≤ ‖A⁻¹‖₂ c ε (‖b‖₂ + ‖A‖₂ ‖d‖₂) ≤ 2 c ε κ₂(A) ‖d‖₂``, since
        ``‖b‖₂ = ‖A d‖₂ ≤ ‖A‖₂ ‖d‖₂``; and ``‖d‖₂ ≤ √n w_max`` for the ``n`` control
        values, as ``d_i = w_i``. At a point ``u_h - 1 = Σ δd_i N_i / W`` and
        ``W ≥ w_min``, as the B-splines are nonnegative and add up to 1, so
        ``|u_h - 1| ≤ ‖δd‖∞ / w_min``. Hence
        ``allowed = 2 c ε κ₂(A) √n w_max / w_min``. The boundary values in ``b``
        come from a first solve with the mass matrix, whose rounding is not in this
        model and is absorbed in ``c``, which stays a heuristic. ``κ₂(A)`` is the
        ratio of the extreme eigenvalues, which Lanczos iteration finds. The bound is
        refused when it is not below 1, the size of the solution: it would pass the
        zero function, which a missing boundary condition gives.

        :returns: The largest error and the allowed one.
        :raises RuntimeError: If the eigenvalue of smallest magnitude is not positive,
            which a positive definite matrix excludes and which makes the ratio of the
            extreme eigenvalues no condition number (an indefinite matrix whose
            eigenvalue nearest 0 is positive passes this test), the allowed error is
            not below 1, or the error exceeds the allowed one.
        """
        solver = IsogeometricSolver.on(self.annulus)
        solution = solver.solve_projected(ufl.as_ufl(1.0))
        measured = float(np.max(np.abs(solver.node_values(solution.function) - 1.0)))

        largest = eigsh(solution.matrix, k=1, which="LA", return_eigenvectors=False)
        # Shift-invert about 0 finds the smallest eigenvalue, which plain Lanczos finds
        # slowly.
        smallest = eigsh(
            solution.matrix, k=1, sigma=0.0, which="LM", return_eigenvectors=False
        )
        # Written as a negation, so that a NaN eigenvalue fails too.
        if not smallest[0] > 0.0:
            raise RuntimeError(
                "exactness check failed: the stiffness matrix is not positive "
                f"definite, its smallest-magnitude eigenvalue is {smallest[0]:.3e}"
            )
        weights = solver.weights
        allowed = (
            2.0
            * self.BACKWARD_ERROR_FACTOR
            * self.EPSILON
            * float(largest[0] / smallest[0])
            * float(np.sqrt(solution.matrix.shape[0]))
            * float(weights.max() / weights.min())
        )
        # Written as a negation, so that a NaN bound fails too.
        if not allowed < 1.0:
            raise RuntimeError(
                f"exactness check failed: the allowed error {allowed:.3e} is not below "
                "1, the size of the solution, so it does not exclude the zero function"
            )
        if not measured <= allowed:
            raise RuntimeError(
                f"exactness check failed: the largest error of u_h - 1 is "
                f"{measured:.3e}, the allowed error is {allowed:.3e}"
            )
        return self.Result(measured=measured, allowed=allowed)

    def check_scale(self) -> tuple[Result, Result]:
        """
        Compare the solution with the exact one over refinements, and at the picture.

        The exact solution is known in closed form (see ``Garland``) and is not computed
        by the solver, so a datum or a solution of the wrong scale shows. It does share
        the geometry map, the quadrature and ``l2_norm`` with the solver, so a fault
        that moves the geometry consistently is not seen. The measured error at a mesh
        is the L² norm of ``u_h - u`` over the norm of ``u``. It is computed on
        ``LEVELS`` meshes, each twice as fine as the one before; the observed order is
        minus the slope of the base-2 logarithm of the error against the index of the
        mesh, counted from the coarsest, fitted by least squares over all of them.

        :returns: The observed order with the smallest accepted one, and the relative
            error at the picture with the largest accepted one.
        :raises RuntimeError: If the observed order is below ``MIN_ORDER`` or the error
            at the picture is above ``MAX_RELATIVE_ERROR``.
        """
        errors = []
        for halvings in range(self.LEVELS - 1, -1, -1):
            solver = IsogeometricSolver.on(self.annulus.coarsened(halvings))
            coordinates = solver.coordinates
            solution = solver.solve_garland(self.garland.extension(coordinates))
            exact = self.garland.exact(coordinates)
            errors.append(
                solver.l2_norm(solver.rational(solution.function) - exact)
                / solver.l2_norm(exact)
            )

        order = -float(np.polyfit(np.arange(self.LEVELS), np.log2(errors), 1)[0])
        # Written as a negation, so that a NaN order fails too.
        if not order >= self.MIN_ORDER:
            raise RuntimeError(
                "scale check failed: the observed order of the L2 error is "
                f"{order:.3f}, the smallest allowed order is {self.MIN_ORDER}"
            )
        if not errors[-1] <= self.MAX_RELATIVE_ERROR:
            raise RuntimeError(
                f"scale check failed: the relative L2 error at the picture is "
                f"{errors[-1]:.3e}, the allowed error is {self.MAX_RELATIVE_ERROR:.3e}"
            )
        return (
            self.Result(measured=order, allowed=self.MIN_ORDER),
            self.Result(measured=errors[-1], allowed=self.MAX_RELATIVE_ERROR),
        )
