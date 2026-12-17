from collections.abc import Callable
from dataclasses import dataclass
from typing import ClassVar, Self

import dolfinx.fem
import dolfinx.fem.petsc
import dolfinx.mesh
import numpy as np
import ufl
from mpi4py import MPI
from numpy.typing import NDArray

from advent.shapes.triangle_mesh import TriangleMesh


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
# housestyle: ignore[dataclass-unvalidated] built by solve only, from dolfinx objects
class PoissonSolution:
    """
    The solution of ``-Δu = f`` with ``u = g`` on the boundary, in linear elements.

    Adapted from the solver of Théophile Boinnard. The nodes are numbered as the degrees
    of freedom of the linear space, so ``points``, ``triangles`` and the arrays of nodal
    values fit together. The code is serial.
    """

    PETSC_PREFIX: ClassVar[str] = "day06_"
    """The options prefix of the PETSc objects of one solve."""

    PETSC_OPTIONS: ClassVar[dict[str, str | bool]] = {
        "ksp_type": "preonly",
        "pc_type": "lu",
        "ksp_error_if_not_converged": True,
    }
    """Direct LU, with an error if PETSc reports a failed solve; no iteration runs."""

    mesh: TriangleMesh
    """The mesh, in its own numbering, which is not that of the nodes here."""

    function: dolfinx.fem.Function
    """The finite element solution ``u_h``."""

    source: dolfinx.fem.Function
    """The source, interpolated in the linear space: the load is computed from it."""

    @classmethod
    def solve(
        cls,
        mesh: TriangleMesh,
        *,
        source: Callable[[NDArray[np.float64]], NDArray[np.float64]],
        boundary_value: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    ) -> Self:
        """
        Solve the problem.

        :param mesh: The mesh.
        :param source: The source ``f``, evaluated at points of shape ``(3, n)``.
        :param boundary_value: The boundary value ``g``, evaluated the same way.
        :returns: The solution.
        """
        domain = mesh.to_dolfinx(MPI.COMM_SELF)
        space = dolfinx.fem.functionspace(domain, ("Lagrange", 1))
        facet_dim = domain.topology.dim - 1
        domain.topology.create_connectivity(facet_dim, domain.topology.dim)
        facets = dolfinx.mesh.exterior_facet_indices(domain.topology)
        dofs = dolfinx.fem.locate_dofs_topological(space, facet_dim, facets)

        datum = dolfinx.fem.Function(space)
        datum.interpolate(boundary_value)
        load = dolfinx.fem.Function(space)
        load.interpolate(source)

        trial, test = ufl.TrialFunction(space), ufl.TestFunction(space)
        problem = dolfinx.fem.petsc.LinearProblem(
            ufl.inner(ufl.grad(trial), ufl.grad(test)) * ufl.dx,
            load * test * ufl.dx,
            bcs=[dolfinx.fem.dirichletbc(datum, dofs)],
            petsc_options_prefix=cls.PETSC_PREFIX,
            petsc_options=cls.PETSC_OPTIONS,
        )
        return cls(mesh=mesh, function=problem.solve(), source=load)

    @property
    def points(self) -> NDArray[np.float64]:
        """The nodes, shape ``(2, n)``."""
        return self.function.function_space.tabulate_dof_coordinates()[:, :2].T

    @property
    def triangles(self) -> NDArray[np.int64]:
        """The nodes of each triangle, counter-clockwise, shape ``(m, 3)``."""
        cells = np.array(self.function.function_space.dofmap.list, dtype=np.int64)
        corners = self.points[:, cells]
        first = corners[:, :, 1] - corners[:, :, 0]
        second = corners[:, :, 2] - corners[:, :, 0]
        clockwise = first[0] * second[1] - first[1] * second[0] < 0.0
        cells[clockwise] = cells[clockwise][:, ::-1]
        return cells

    @property
    def values(self) -> NDArray[np.float64]:
        """The nodal values of ``u_h``, shape ``(n,)``."""
        return self.function.x.array
