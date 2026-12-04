from dataclasses import dataclass
from typing import ClassVar

import dolfinx.fem
import dolfinx.mesh
import numpy as np
import ufl
from numpy.typing import NDArray
from scipy.sparse.linalg import eigsh

from dirichlet_solver import DirichletSolver


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
# housestyle: ignore[dataclass-unvalidated] any solver is legal
class PatchTest:
    """
    The patch test: P1 elements reproduce an affine function at the nodes.

    With ``f = 0`` and the datum ``g(x, y) = OFFSET + SLOPE_X x + SLOPE_Y y`` on the
    boundary, ``g`` itself is the discrete solution: for a hat function ``φ`` of an
    interior node, ``∫ ∇g · ∇φ = ∫ (∂g/∂n) φ = 0`` since ``φ`` vanishes on the
    boundary, and P1 holds ``g`` exactly. So the nodal error of the solve is rounding
    error alone, whatever the mesh. The test runs through the same ``DirichletSolver``
    as the picture, so it exercises its boundary conditions and the structure of its
    stiffness matrix. With ``f = 0`` it cannot see the scale of the stiffness form, a
    constant coefficient matrix in it, nor the load vector: the homogeneous problem has
    the same solution for any such change. ``weak_form_residual`` is the second check,
    for those. A wrong sign of the form is not seen by the nodal error either. ``run``
    refuses a matrix whose smallest-magnitude eigenvalue is not positive, which a
    negated form of ordinary scale has, because the identity rows contribute the
    eigenvalue 1; with a scale far from 1 the sign goes unseen. The allowed error
    grows with the condition number of the matrix, so ``run`` also refuses an allowed
    error that is not below ``‖g‖∞``: such a bound passes the zero function, whose
    nodal error is ``‖g‖∞``. That is how a missing boundary condition, which makes
    the matrix singular, is seen.
    """

    OFFSET: ClassVar[float] = 1.0
    """The value of the datum at the origin."""

    SLOPE_X: ClassVar[float] = 2.0
    """The slope of the datum along the first axis."""

    SLOPE_Y: ClassVar[float] = -3.0
    """The slope of the datum along the second axis."""

    BACKWARD_ERROR_FACTOR: ClassVar[float] = 10.0
    """
    The factor ``c`` in the backward errors ``‖ΔA‖ ≤ c ε ‖A‖`` and ``‖Δb‖ ≤ c ε ‖b‖``;
    a heuristic.

    Chosen, not derived: LU errors follow the factors, which fill-in makes denser than
    ``A``, and 10 is a round margin with no bound behind it. See ``PatchTest.run`` and
    ``PatchTest.weak_form_residual``.
    """

    SOURCE_OFFSET: ClassVar[float] = 1.0
    """
    The constant part of the source ``f`` of the residual check.

    An arbitrary nonzero test datum, not a tolerance: any nonzero value gives a load
    vector that the check can see. 1 keeps the source of order 1 on the mesh.
    """

    SOURCE_PRODUCT: ClassVar[float] = 2.0
    """
    The coefficient of ``x y`` in the source of the residual check.

    The source is ``SOURCE_OFFSET + SOURCE_PRODUCT x y``, of degree 2; the ``x y`` term
    breaks the symmetry of the snowman. The value 2 is an arbitrary nonzero test datum,
    not a tolerance.
    """

    solver: DirichletSolver
    """The solver, on the mesh of the picture."""

    @dataclass(frozen=True, slots=True, kw_only=True)
    class Result:
        """The outcome of the patch test."""

        error: float
        """The largest nodal error, ``max |u_h - g|`` over the nodes."""

        allowed: float
        """The largest error the rounding of the solve explains."""

    @dataclass(frozen=True, slots=True, kw_only=True)
    class WeakFormResult:
        """The outcome of the residual check."""

        residual: float
        """The largest residual of the weak form, ``max |r_i|`` over interior nodes."""

        allowed: float
        """The largest residual the rounding of the solve explains."""

    def run(self) -> Result:
        """
        Solve the patch problem and bound its nodal error.

        The allowed error comes from the perturbation argument for a linear system.
        Let ``ε`` be the machine epsilon of double precision, ``A`` the matrix that was
        factorised and ``u`` the exact discrete solution, which is ``g`` at the nodes.
        The computed solution solves a system whose matrix and right-hand side carry
        rounding errors of relative size ``c ε``, with ``c`` the
        ``BACKWARD_ERROR_FACTOR``. To first order the error ``e`` then satisfies
        ``‖e‖₂ ≤ c ε κ₂(A) ‖u‖₂``, and the largest nodal error is at most ``‖e‖₂``.
        With ``n`` nodes ``‖u‖₂ ≤ √n ‖g‖∞``, so
        ``allowed = c ε κ₂(A) √n ‖g‖∞``. The condition number ``κ₂(A)`` is the ratio
        of the extreme eigenvalues of ``A``, which Lanczos iteration finds to far more
        digits than this bound needs. The boundary rows of ``A`` are identity rows, so
        its spectrum is that of the interior block plus the value 1. Where that value
        lies between the extreme eigenvalues, as on the meshes of this day, ``κ₂(A)``
        is that of the interior block, and otherwise the identity rows only enlarge
        it. A direct solver has no stopping
        tolerance to add.

        :returns: The error and the allowed error.
        :raises RuntimeError: If the smallest-magnitude eigenvalue of the matrix is not
            positive, so that the condition number the bound needs is not defined, or
            if the allowed error is not below ``‖g‖∞``, so that the test does not
            exclude the zero function.
        """
        space = self.solver.space
        mesh = space.mesh
        solution = self.solver.solve(
            # A constant, because UFL needs an expression to build the load form from.
            source=dolfinx.fem.Constant(mesh, dolfinx.default_scalar_type(0.0)),
            boundary_value=self._datum,
        )
        exact = self._datum(space.tabulate_dof_coordinates().T)
        error = float(np.max(np.abs(solution.function.x.array - exact)))

        largest = eigsh(solution.matrix, k=1, which="LA", return_eigenvectors=False)
        # Shift-invert about 0 finds the smallest eigenvalue, which plain Lanczos
        # finds slowly.
        smallest = eigsh(
            solution.matrix, k=1, sigma=0.0, which="LM", return_eigenvectors=False
        )
        # Written as a negation, so that a NaN eigenvalue fails too.
        if not smallest[0] > 0.0:
            raise RuntimeError(
                "patch test failed: the stiffness matrix is not positive definite, "
                f"its smallest-magnitude eigenvalue is {smallest[0]:.3e}"
            )
        condition = float(largest[0] / smallest[0])
        datum_norm = float(np.max(np.abs(exact)))
        allowed = (
            self.BACKWARD_ERROR_FACTOR
            * float(np.finfo(np.float64).eps)
            * condition
            * float(np.sqrt(exact.size))
            * datum_norm
        )
        # The zero function has nodal error ``datum_norm``, so a bound at or above it
        # does not exclude it. Written as a negation, so that a NaN bound fails too.
        if not allowed < datum_norm:
            raise RuntimeError(
                f"patch test failed: the allowed error {allowed:.3e} is not below "
                f"the size {datum_norm:.3e} of the datum, so it does not exclude the "
                "zero function; the condition number of the matrix is "
                f"{condition:.3e}, which a missing boundary condition makes huge"
            )
        return self.Result(error=error, allowed=allowed)

    def weak_form_residual(self) -> WeakFormResult:
        """
        Solve with a source and bound the residual of the weak form at the solution.

        The discrete solution ``u_h`` satisfies ``∫ ∇u_h · ∇φ_i = ∫ f φ_i`` for the hat
        function ``φ_i`` of every interior node ``i``. The residual vector ``r`` with
        these differences as entries is assembled here from the solution, by a form
        written afresh and not by the solver, so it holds the scale of the stiffness
        form and the load vector of the solver to account, and its nodal error is not
        needed: no exact solution is known for ``f ≠ 0``. The cells of the mesh are
        affine, so the integrals of the polynomial source and datum are exact with the
        quadrature degree that UFL estimates. A solver that integrates less exactly
        shows in the residual only where the cells are large enough: on the mesh of
        the picture a load rule of degree 1 does, one of degree 2 does not.

        The solver factorised the matrix ``A`` and the computed solution ``x`` solves
        ``(A + ΔA) x = b + Δb`` with ``‖ΔA‖ ≤ c ε ‖A‖`` and ``‖Δb‖ ≤ c ε ‖b‖``, ``c``
        the ``BACKWARD_ERROR_FACTOR`` and ``ε`` the machine epsilon of double
        precision; ``b`` is the load vector with the datum lifted, as dolfinx applies
        it. On the interior rows ``A x - b`` is the residual ``r``, since ``A`` there
        is the interior block of the stiffness matrix ``K`` and the lifted terms are
        the products of ``K`` with the datum. So
        ``‖r‖₂ ≤ c ε (‖A‖₂ ‖x‖₂ + ‖b‖₂)``, and to first order ``‖b‖₂ ≈ ‖A x‖₂ ≤
        ‖A‖₂ ‖x‖₂``. The norm of ``A`` is taken from ``K`` assembled here, and not from
        the matrix of the solver, so that a solver whose form has a wrong scale does
        not enlarge its own bound: ``A`` is the interior block of ``K`` and identity
        rows, so ``‖A‖₂ ≤ max(‖K‖₂, 1)``. Then
        ``allowed = 2 c ε max(‖K‖₂, 1) ‖x‖₂``. The bound holds for any condition
        number: it is a residual, not an error, which is why it can be checked where
        the error cannot. The largest entry of ``r`` is at most ``‖r‖₂``. The rounding
        of the assembly of ``r`` itself is of the same order for a few terms per row,
        and is absorbed in ``c``, which stays a heuristic. The mesh and the solver
        are serial, as ``DirichletSolver`` is.

        :returns: The largest residual over the interior nodes and the allowed one.
        """
        space = self.solver.space
        mesh = space.mesh
        coordinates = ufl.SpatialCoordinate(mesh)
        source = self.SOURCE_OFFSET + self.SOURCE_PRODUCT * (
            coordinates[0] * coordinates[1]
        )
        solution = self.solver.solve(source=source, boundary_value=self._datum)

        trial = ufl.TrialFunction(space)
        test = ufl.TestFunction(space)
        residual = dolfinx.fem.assemble_vector(
            dolfinx.fem.form(
                (ufl.inner(ufl.grad(solution.function), ufl.grad(test)) - source * test)
                * ufl.dx
            )
        ).array
        facet_dim = mesh.topology.dim - 1
        mesh.topology.create_connectivity(facet_dim, mesh.topology.dim)
        boundary = dolfinx.fem.locate_dofs_topological(
            space, facet_dim, dolfinx.mesh.exterior_facet_indices(mesh.topology)
        )
        interior = np.setdiff1d(np.arange(space.dofmap.index_map.size_local), boundary)

        stiffness = dolfinx.fem.assemble_matrix(
            dolfinx.fem.form(ufl.inner(ufl.grad(trial), ufl.grad(test)) * ufl.dx)
        ).to_scipy()
        norm = eigsh(stiffness, k=1, which="LA", return_eigenvectors=False)
        allowed = (
            2.0
            * self.BACKWARD_ERROR_FACTOR
            * float(np.finfo(np.float64).eps)
            * max(float(norm[0]), 1.0)
            * float(np.linalg.norm(solution.function.x.array))
        )
        return self.WeakFormResult(
            residual=float(np.max(np.abs(residual[interior]))), allowed=allowed
        )

    @classmethod
    def _datum(cls, x: NDArray[np.float64]) -> NDArray[np.float64]:
        """
        Evaluate the affine datum.

        :param x: The points, shape ``(3, n)``.
        :returns: The values, shape ``(n,)``.
        """
        return cls.OFFSET + cls.SLOPE_X * x[0] + cls.SLOPE_Y * x[1]
