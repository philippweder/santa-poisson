import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Self

import numpy as np
import ufl
from dolfinx import fem
from dolfinx.fem.petsc import LinearProblem
from dolfinx.mesh import Mesh, exterior_facet_indices
from numpy.typing import NDArray
from scipy.sparse import csr_matrix


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class HarmonicSolution:
    """The solution of ``-Δu = 0`` for Dirichlet data, with its system matrix."""

    function: fem.Function
    """The finite element solution, in the Lagrange space of the given degree."""

    matrix: csr_matrix
    """The matrix the solver factored: stiffness matrix with the boundary rows set."""

    def __post_init__(self) -> None:
        """
        Refuse a matrix that is not square.

        :raises ValueError: If ``matrix`` is not square.
        """
        rows, columns = self.matrix.shape
        if rows != columns:
            raise ValueError(f"matrix must be square, got shape {self.matrix.shape}")

    @property
    def condition(self) -> float:
        """
        The condition number of ``matrix`` in the induced max norm, the largest row sum.

        It is computed from a dense copy at each call, in cubic time and quadratic
        memory in the number of unknowns, so it is meant for a few hundred of them.
        """
        return float(np.linalg.cond(self.matrix.toarray(), math.inf))

    @classmethod
    def solve(
        cls,
        *,
        mesh: Mesh,
        degree: int,
        boundary_data: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    ) -> Self:
        """
        Solve ``-Δu = 0`` with ``u = g`` on the whole boundary, by one direct solve.

        The solve is an LU factorisation: there is no stopping tolerance. A failed
        factorisation raises a ``PETSc.Error`` instead of returning a wrong function:
        ``LinearProblem.solve`` does not check convergence by itself. The data ``g``
        is interpolated at the boundary nodes of the Lagrange space.

        :param mesh: The mesh of the domain.
        :param degree: The degree of the Lagrange elements.
        :param boundary_data: The data ``g``, as a function of the points ``x`` of
            shape ``(3, n)``, which returns ``n`` values.
        :returns: The solution and the system matrix.
        :raises petsc4py.PETSc.Error: If the factorisation fails.
        """
        space = fem.functionspace(mesh, ("Lagrange", degree))
        data = fem.Function(space)
        data.interpolate(boundary_data)
        facet_dim = mesh.topology.dim - 1
        mesh.topology.create_connectivity(facet_dim, mesh.topology.dim)
        boundary_dofs = fem.locate_dofs_topological(
            space, facet_dim, exterior_facet_indices(mesh.topology)
        )

        trial, test = ufl.TrialFunction(space), ufl.TestFunction(space)
        problem = LinearProblem(
            ufl.inner(ufl.grad(trial), ufl.grad(test)) * ufl.dx,
            ufl.inner(fem.Constant(mesh, 0.0), test) * ufl.dx,
            bcs=[fem.dirichletbc(data, boundary_dofs)],
            petsc_options={
                "ksp_type": "preonly",
                "pc_type": "lu",
                "pc_factor_mat_solver_type": "mumps",
                "ksp_error_if_not_converged": True,
            },
            petsc_options_prefix="day05_",
        )
        function = problem.solve()

        # The problem owns its PETSc matrix and frees it with itself, so keep a copy.
        indptr, indices, values = problem.A.getValuesCSR()
        size = space.dofmap.index_map.size_global
        matrix = csr_matrix((values, indices, indptr), shape=(size, size))

        return cls(function=function, matrix=matrix)
