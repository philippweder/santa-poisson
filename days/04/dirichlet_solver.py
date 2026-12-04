from collections.abc import Callable
from dataclasses import dataclass
from typing import ClassVar, Self

import dolfinx.fem
import dolfinx.fem.petsc
import dolfinx.mesh
import numpy as np
import scipy.sparse
import ufl
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
# housestyle: ignore[dataclass-unvalidated] any function space on a mesh is legal
class DirichletSolver:
    """
    Solve ``-Δu = f`` with ``u = g`` on the whole boundary, in P1 Lagrange elements.

    The linear system is solved by a direct LU factorisation, in serial.
    """

    PETSC_PREFIX: ClassVar[str] = "day04_"
    """The options prefix of the PETSc objects of one solve."""

    PETSC_OPTIONS: ClassVar[dict[str, str | bool]] = {
        "ksp_type": "preonly",
        "pc_type": "lu",
        "ksp_error_if_not_converged": True,
    }
    """Direct LU, with an error if PETSc reports a failed solve; no iteration runs."""

    @dataclass(frozen=True, slots=True, kw_only=True, eq=False)
    class Solution:
        """The result of one solve."""

        function: dolfinx.fem.Function
        """The finite element solution."""

        matrix: scipy.sparse.csr_matrix
        """
        The matrix that was factorised.

        The boundary rows and columns are those of the identity, as dolfinx applies a
        Dirichlet condition, so the matrix is symmetric positive definite.
        """

    space: dolfinx.fem.FunctionSpace
    """The P1 Lagrange space on the mesh."""

    @classmethod
    def on(cls, mesh: dolfinx.mesh.Mesh) -> Self:
        """
        Return the solver on the triangles of ``mesh``.

        :param mesh: The mesh.
        :returns: The solver, in the space of P1 Lagrange elements on ``mesh``.
        """
        return cls(space=dolfinx.fem.functionspace(mesh, ("Lagrange", 1)))

    def solve(
        self,
        *,
        source: ufl.core.expr.Expr,
        boundary_value: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    ) -> Solution:
        """
        Solve the problem.

        :param source: The right-hand side ``f``, a UFL expression on the mesh.
        :param boundary_value: The boundary datum ``g``, evaluated at points ``x`` of
            shape ``(3, n)``, which returns an array of shape ``(n,)``.
        :returns: The solution and the matrix that was factorised.
        """
        mesh = self.space.mesh
        facet_dim = mesh.topology.dim - 1
        mesh.topology.create_connectivity(facet_dim, mesh.topology.dim)
        facets = dolfinx.mesh.exterior_facet_indices(mesh.topology)
        dofs = dolfinx.fem.locate_dofs_topological(self.space, facet_dim, facets)
        datum = dolfinx.fem.Function(self.space)
        datum.interpolate(boundary_value)

        trial = ufl.TrialFunction(self.space)
        test = ufl.TestFunction(self.space)
        problem = dolfinx.fem.petsc.LinearProblem(
            ufl.inner(ufl.grad(trial), ufl.grad(test)) * ufl.dx,
            ufl.inner(source, test) * ufl.dx,
            bcs=[dolfinx.fem.dirichletbc(datum, dofs)],
            petsc_options_prefix=self.PETSC_PREFIX,
            petsc_options=self.PETSC_OPTIONS,
        )
        function = problem.solve()
        indptr, indices, data = problem.A.getValuesCSR()
        matrix = scipy.sparse.csr_matrix(
            (data, indices, indptr), shape=problem.A.getSize()
        )
        return self.Solution(function=function, matrix=matrix)
