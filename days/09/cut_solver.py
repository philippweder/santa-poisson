from dataclasses import dataclass
from typing import ClassVar

import cutfemx
import cutfemx.petsc
import numpy as np
import scipy.sparse
import ufl
from dolfinx import fem
from numpy.typing import NDArray
from petsc4py import PETSc

from cut_domain import CutDomain


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
# housestyle: ignore[dataclass-unvalidated] any cut domain is legal
class CutSolver:
    """
    Solve ``-Δu = f`` in a cut domain, with ``u = g`` on its boundary, in P1 elements.

    The boundary condition is imposed by Nitsche's symmetric method on the zero
    contour of the level set, and the facets that bound the cut cells carry a ghost
    penalty on the jump of the normal derivative. The degrees of freedom whose support
    misses the discrete domain are inactive: their rows are replaced by identity rows
    with a zero right-hand side, as ``cutfemx.petsc.deactivate_outside`` does. The
    linear system is solved by a direct LU factorisation, in serial.
    """

    NITSCHE_PENALTY: ClassVar[float] = 40.0
    """
    The Nitsche penalty gamma in ``gamma / h u v`` on the boundary; a heuristic.

    The value of the CutFEMx Poisson demo, as in ``environments/smoke``; not derived
    from the inverse inequality that stability needs gamma to exceed.
    """

    GHOST_PENALTY: ClassVar[float] = 0.1
    """
    The weight of the ghost penalty ``weight h [∂n u][∂n v]``; a heuristic.

    The value of ``environments/smoke``, not derived. The penalty is meant to keep the
    conditioning of the matrix independent of how small a piece a cut leaves.
    """

    @dataclass(frozen=True, slots=True, kw_only=True, eq=False)
    class Solution:
        """The result of one solve."""

        function: fem.Function
        """The finite element solution, zero at the inactive degrees of freedom."""

        matrix: scipy.sparse.csr_matrix
        """The matrix that was factorised; the inactive dofs have identity rows."""

        load: NDArray[np.float64]
        """The right-hand side that was factorised, zero at the inactive dofs."""

        active_dofs: NDArray[np.int32]
        """The degrees of freedom whose support meets the discrete domain."""

        active_cells: NDArray[np.int32]
        """The background cells that meet the discrete domain."""

    domain: CutDomain
    """The cut domain."""

    def solve(
        self, *, source: ufl.core.expr.Expr, datum: ufl.core.expr.Expr
    ) -> Solution:
        """
        Solve the problem.

        :param source: The right-hand side ``f``, a UFL expression on the background
            mesh.
        :param datum: The boundary datum ``g``, a UFL expression on the background
            mesh.
        :returns: The solution, and the system that gave it.
        :raises RuntimeError: If the direct solver reports that it failed.
        """
        domain = self.domain
        trial = ufl.TrialFunction(domain.space)
        test = ufl.TestFunction(domain.space)
        normal = cutfemx.normal(domain.level_set)
        facet_normal = ufl.FacetNormal(domain.mesh)
        size = ufl.CellDiameter(domain.mesh)
        gamma = self.NITSCHE_PENALTY

        form = ufl.inner(ufl.grad(trial), ufl.grad(test)) * domain.domain_measure
        form += (
            -ufl.dot(ufl.grad(trial), normal) * test
            - ufl.dot(ufl.grad(test), normal) * trial
            + gamma / size * trial * test
        ) * domain.boundary_measure
        form += (
            self.GHOST_PENALTY
            * ufl.avg(size)
            * ufl.inner(
                ufl.jump(ufl.grad(trial), facet_normal),
                ufl.jump(ufl.grad(test), facet_normal),
            )
            * domain.ghost_measure
        )
        load = source * test * domain.domain_measure
        load += (
            -ufl.dot(ufl.grad(test), normal) * datum + gamma / size * datum * test
        ) * domain.boundary_measure

        compiled = cutfemx.fem.form(form)
        matrix = cutfemx.petsc.assemble_matrix(compiled)
        matrix.assemble()
        vector = cutfemx.petsc.assemble_vector(cutfemx.fem.form(load))
        vector.assemble()
        # The sparsity pattern has no entry in the row of an inactive dof, and PETSc
        # drops a value inserted outside the pattern unless the matrix accepts new
        # nonzeros; as in environments/smoke/cut_order.py.
        matrix.setOption(PETSc.Mat.Option.NEW_NONZERO_LOCATIONS, flag=True)
        active = cutfemx.fem.active_domain(compiled)
        cutfemx.petsc.deactivate_outside(matrix, vector, active)
        matrix.assemble()
        vector.assemble()

        solver = PETSc.KSP().create(domain.mesh.comm)
        solver.setOperators(matrix)
        solver.setType("preonly")
        solver.getPC().setType("lu")
        solver.getPC().setFactorSolverType("mumps")
        values = matrix.createVecRight()
        solver.solve(vector, values)
        if solver.getConvergedReason() <= 0:
            raise RuntimeError(
                f"the direct solve failed, PETSc reason {solver.getConvergedReason()}"
            )

        function = fem.Function(domain.space, name="u_h")
        function.x.array[:] = values.getArray()
        indptr, indices, data = matrix.getValuesCSR()
        dofs = np.setdiff1d(
            np.arange(domain.space.dofmap.index_map.size_local), active.inactive_dofs
        )
        return self.Solution(
            function=function,
            matrix=scipy.sparse.csr_matrix(
                (data, indices, indptr), shape=matrix.getSize()
            ),
            load=vector.getArray().copy(),
            active_dofs=dofs.astype(np.int32),
            active_cells=np.asarray(active.active_cells, dtype=np.int32),
        )
