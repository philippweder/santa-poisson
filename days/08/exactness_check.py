from dataclasses import dataclass
from typing import ClassVar

import dolfinx.fem
import dolfinx.mesh
import numpy as np
import ufl
from scipy.sparse.linalg import eigsh

from sipg_solver import SipgSolver


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
# housestyle: ignore[dataclass-unvalidated] any mesh is legal
class ExactnessCheck:
    """
    The exactness check: SIPG reproduces an affine function at every degree of freedom.

    Take ``κ = 1``, ``f = 0`` and the weak boundary datum
    ``g(x, y) = OFFSET + SLOPE_X x + SLOPE_Y y``. The function ``g`` is in the space,
    since P1 holds every affine function, so it is the discrete solution if
    ``a(g, v) = l(v)`` for every discrete ``v``. Here is why it is. Across an interior
    facet ``g`` does not jump, so the penalty term and the second consistency term of
    ``a`` vanish, and ``{∇g}_ω = ∇g``, because the weights sum to 1 and ``∇g`` is
    constant, which fixes the first consistency term. On a boundary facet the terms of
    ``a`` that hold ``g`` are those of ``l``, and what remains is
    ``∫ ∇g·∇v dx - ∑ ∫ ∇g·[v] ds - ∫ ∇g·n v ds`` over the cells, interior facets and
    boundary. On a cell ``K``, ``∫_K ∇g·∇v = ∫_∂K ∇g·n_K v``, as ``Δg = 0``; summed
    over the cells, the facet integrals are exactly the other two terms, with the
    opposite sign. So the difference is 0, and the nodal error of the solve is rounding
    error alone, whatever the mesh. All integrands are polynomials on affine cells with
    a constant ``κ``, which UFL integrates exactly with the quadrature degree it
    estimates.

    The solve runs through the same ``SipgSolver`` as the picture, so the check sees its
    consistency terms and the way it sets the weak boundary condition. Since ``g`` does
    not jump, its nodal error does not see the penalty across interior facets, nor,
    with ``κ = 1`` and ``f = 0``, the weights ``ω``, which are 1/2 for equal
    coefficients, nor the scale of the load, which a homogeneous problem does not feel.
    ``ScaleCheck`` and ``WeightsCheck`` are for the scale and the weights.
    """

    OFFSET: ClassVar[float] = 1.0
    """The value of the datum at the origin."""

    SLOPE_X: ClassVar[float] = 2.0
    """The slope of the datum along the first axis."""

    SLOPE_Y: ClassVar[float] = -3.0
    """The slope of the datum along the second axis."""

    ASYMMETRY_FACTOR: ClassVar[float] = 100.0
    """
    The asymmetry of the matrix that is allowed, in ``ε`` times its largest entry.

    A heuristic: entries are sums of a few rounded products, and 100 is a round margin
    over that. A consistency term of the wrong sign gives asymmetry of the entry size.
    """

    mesh: dolfinx.mesh.Mesh
    """The mesh of the picture."""

    @dataclass(frozen=True, slots=True, kw_only=True)
    class Result:
        """The outcome of the exactness check."""

        error: float
        """The largest nodal error, ``max |u_h - g|`` over the degrees of freedom."""

        allowed: float
        """The largest error the rounding of the solve explains."""

    def verify(self) -> Result:
        """
        Solve the affine problem and check its nodal error against the allowed one.

        The allowed error comes from the perturbation argument for a linear system. Let
        ``ε`` be the machine epsilon of double precision, ``A`` the matrix that was
        factorised, ``b`` its right-hand side and ``u`` the exact discrete solution,
        which is ``g`` at the degrees of freedom. The computed vector ``û`` solves
        ``(A + ΔA) û = b + Δb`` with ``‖ΔA‖ ≤ c ε ‖A‖`` and ``‖Δb‖ ≤ c ε ‖b‖``, where
        ``c`` is ``SipgSolver.BACKWARD_ERROR_FACTOR``. To first order the error
        ``e = û - u`` satisfies ``A e = Δb - ΔA u``, so
        ``‖e‖₂ ≤ ‖A⁻¹‖₂ c ε (‖b‖₂ + ‖A‖₂ ‖u‖₂)``, and ``‖b‖₂ = ‖A u‖₂ ≤ ‖A‖₂ ‖u‖₂``
        gives ``‖e‖₂ ≤ 2 c ε κ₂(A) ‖u‖₂``. The largest nodal error is at most
        ``‖e‖₂``, and with ``n`` degrees of freedom ``‖u‖₂ ≤ √n ‖g‖∞``, so
        ``allowed = 2 c ε κ₂(A) √n ‖g‖∞``.

        The method is symmetric, so ``A`` is symmetric up to rounding, and the check
        refuses a matrix whose asymmetry exceeds ``ASYMMETRY_FACTOR`` times ``ε`` times
        its largest entry. Then ``κ₂(A)`` is the ratio of the largest to the smallest
        magnitude of an eigenvalue of its symmetric part, which Lanczos iteration finds
        to far more digits than this bound needs. A direct
        solver has no stopping tolerance to add. The allowed error grows with
        ``κ₂(A)``, so the check also refuses an allowed error that is not below
        ``‖g‖∞``: such a bound passes the zero function, whose nodal error is ``‖g‖∞``.

        The check also refuses a matrix whose largest-magnitude or smallest-magnitude
        eigenvalue is not positive. A penalty below what coercivity needs makes the
        matrix indefinite, and one of the two is then often negative. It is a test of
        the penalty ``SipgSolver.PENALTY``, not a proof of positive definiteness: an
        indefinite matrix can have a positive eigenvalue nearer to zero than every
        negative one.

        :returns: The error and the allowed error.
        :raises RuntimeError: If the matrix is not symmetric within the allowed
            asymmetry, its largest- or smallest-magnitude eigenvalue is not positive,
            the allowed error is not below ``‖g‖∞``, so that the check does not exclude
            the zero function, or the nodal error is not within the allowed one.
        """
        unit = dolfinx.fem.Function(dolfinx.fem.functionspace(self.mesh, ("DG", 0)))
        unit.x.array[:] = 1.0
        solver = SipgSolver.on(unit)
        coordinates = ufl.SpatialCoordinate(self.mesh)
        datum = (
            self.OFFSET + self.SLOPE_X * coordinates[0] + self.SLOPE_Y * coordinates[1]
        )
        solution = solver.solve(
            # A constant, because UFL needs an expression to build the load form from.
            source=dolfinx.fem.Constant(self.mesh, dolfinx.default_scalar_type(0.0)),
            boundary_value=datum,
        )

        points = solver.space.tabulate_dof_coordinates().T
        exact = self.OFFSET + self.SLOPE_X * points[0] + self.SLOPE_Y * points[1]
        error = float(np.max(np.abs(solution.function.x.array - exact)))

        asymmetry = float(abs(solution.matrix - solution.matrix.T).max())
        entry = float(abs(solution.matrix).max())
        # Written as a negation, so that a NaN asymmetry fails too.
        if (
            not asymmetry
            <= self.ASYMMETRY_FACTOR * float(np.finfo(np.float64).eps) * entry
        ):
            raise RuntimeError(
                f"exactness check failed: the matrix has asymmetry {asymmetry:.3e} "
                f"against a largest entry {entry:.3e}, but SIPG is symmetric"
            )
        symmetric = 0.5 * (solution.matrix + solution.matrix.T)
        largest = eigsh(symmetric, k=1, which="LM", return_eigenvectors=False)
        # Shift-invert about 0 finds the smallest magnitude, which plain Lanczos
        # finds slowly.
        smallest = eigsh(
            symmetric, k=1, sigma=0.0, which="LM", return_eigenvectors=False
        )
        # Written as a negation, so that a NaN eigenvalue fails too. A negative
        # largest one is refused here, not as a negative allowed error below.
        if not (largest[0] > 0.0 and smallest[0] > 0.0):
            raise RuntimeError(
                "exactness check failed: the matrix is not positive definite, its "
                f"largest-magnitude eigenvalue is {largest[0]:.3e} and its "
                f"smallest-magnitude eigenvalue is {smallest[0]:.3e}; the penalty "
                f"{SipgSolver.PENALTY:g} may be too small"
            )
        condition = float(largest[0] / smallest[0])
        datum_norm = float(np.max(np.abs(exact)))
        allowed = (
            2.0
            * SipgSolver.BACKWARD_ERROR_FACTOR
            * float(np.finfo(np.float64).eps)
            * condition
            * float(np.sqrt(exact.size))
            * datum_norm
        )
        # The zero function has nodal error ``datum_norm``, so a bound at or above it
        # does not exclude it. Written as a negation, so that a NaN bound fails too.
        if not allowed < datum_norm:
            raise RuntimeError(
                f"exactness check failed: the allowed error {allowed:.3e} is not below "
                f"the size {datum_norm:.3e} of the datum, so it does not exclude the "
                f"zero function; the condition number of the matrix is {condition:.3e}"
            )
        # Written as a negation, so that a NaN error fails the check.
        if not error <= allowed:
            raise RuntimeError(
                f"exactness check failed: the largest nodal error is {error:.3e}, "
                f"the allowed error is {allowed:.3e}"
            )
        return self.Result(error=error, allowed=allowed)
