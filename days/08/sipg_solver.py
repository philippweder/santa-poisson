from dataclasses import dataclass
from typing import ClassVar, Self

import dolfinx.fem
import dolfinx.fem.petsc
import numpy as np
import scipy.sparse
import ufl


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class SipgSolver:
    """
    Solve ``-∇·(κ∇u) = f`` with ``u = g`` on the boundary by the SIPG method, in P1.

    SIPG is the symmetric interior penalty method on discontinuous P1: the space holds
    functions that are linear on each triangle and jump across its edges, and the jumps
    are paid for in the bilinear form. On an interior facet ``F`` between the cells
    ``+`` and ``-``, with ``κ`` constant on each cell, the form uses the average
    ``{κ∇u}_ω = ω₊ κ₊ ∇u₊ + ω₋ κ₋ ∇u₋`` with ``ω± = κ∓ / (κ₊ + κ₋)``, the jump
    ``[v] = v₊ n₊ + v₋ n₋`` and the penalty ``gamma κ_F / h_F``. Here ``κ_F`` is the
    harmonic mean ``2 κ₊ κ₋ / (κ₊ + κ₋)`` and ``h_F`` the mean of the diameters of the
    two cells. The weights make the flux that the average stands for the same from
    either side, whatever the jump of ``κ``. On a boundary facet the condition is weak:
    the same terms stand with ``κ`` and ``h`` of the cell and the datum ``g`` in place
    of the neighbour. The system is solved by a direct LU factorisation, in serial.

    The form, with the sum over the interior facets ``F_i`` and the boundary facets
    ``F_b``::

        a(u, v) = ∫ κ ∇u·∇v dx
                  - ∑_{F_i} ∫ ({κ∇u}_ω·[v] + {κ∇v}_ω·[u]) ds
                  + ∑_{F_i} ∫ gamma κ_F / h_F (u₊ - u₋)(v₊ - v₋) ds
                  - ∑_{F_b} ∫ (κ ∇u·n v + κ ∇v·n u) ds
                  + ∑_{F_b} ∫ gamma κ / h u v ds
        l(v)    = ∫ f v dx - ∑_{F_b} ∫ (κ ∇v·n g - gamma κ / h g v) ds

    Precision contract: ``float64`` throughout. The tolerances of the checks that use
    this solver are derived from the machine epsilon and the backward error of the LU
    factorisation.
    """

    PENALTY: ClassVar[float] = 20.0
    """
    The penalty parameter ``gamma``; a heuristic, not derived.

    SIPG needs it above a constant of the cell shape; 20 is a round value. Only a much
    smaller one is seen, and only on the ``κ = 1`` matrix of ``ExactnessCheck``.
    """

    BACKWARD_ERROR_FACTOR: ClassVar[float] = 10.0
    """
    The factor ``c`` in the backward errors ``‖ΔA‖ ≤ c ε ‖A‖`` and ``‖Δb‖ ≤ c ε ‖b‖``.

    A heuristic, as on day 04: LU errors follow the factors, which fill-in makes denser
    than ``A``, and 10 is a round margin with no bound behind it.
    """

    PETSC_PREFIX: ClassVar[str] = "day08_sipg_"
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
        """The discontinuous P1 solution."""

        matrix: scipy.sparse.csr_matrix
        """The matrix of ``a`` that was factorised; there is no boundary condition."""

    kappa: dolfinx.fem.Function
    """The coefficient ``κ``, a function in the space of piecewise constants."""

    space: dolfinx.fem.FunctionSpace
    """The space of discontinuous P1 functions on the mesh of ``kappa``."""

    def __post_init__(self) -> None:
        """
        Refuse a coefficient that is not piecewise constant, or not positive.

        :raises ValueError: If ``kappa`` is not in a space of degree 0, does not live on
            the mesh of ``space``, has a value that is not positive, or the mesh is
            shared by more than one MPI process.
        """
        # The assembled matrix, the load and the norms of the checks are local.
        if self.space.mesh.comm.size != 1:
            raise ValueError(
                "the solver runs in serial; the mesh must have one process"
            )
        if self.kappa.function_space.ufl_element().embedded_superdegree != 0:
            raise ValueError("kappa must be piecewise constant, in a degree 0 space")
        if self.kappa.function_space.mesh is not self.space.mesh:
            raise ValueError("kappa and space must live on the same mesh")
        # Written as a negation, so that a NaN value is refused too.
        if not np.all(self.kappa.x.array > 0.0):
            raise ValueError("kappa must be positive in every cell")

    @classmethod
    def on(cls, kappa: dolfinx.fem.Function) -> Self:
        """
        Return the solver on the mesh of ``kappa``.

        :param kappa: The coefficient, piecewise constant on the cells of its mesh.
        :returns: The solver, in the space of discontinuous P1 functions on that mesh.
        """
        mesh = kappa.function_space.mesh
        return cls(kappa=kappa, space=dolfinx.fem.functionspace(mesh, ("DG", 1)))

    def _average_flux(self, w: ufl.core.expr.Expr) -> ufl.core.expr.Expr:
        """
        Return the weighted average ``{κ∇w}_ω`` on an interior facet.

        Each side is weighted with the coefficient of the other side, so that
        ``ω₊ κ₊ = ω₋ κ₋`` and the two sides carry the same share of the flux.

        :param w: The function whose gradient is averaged.
        :returns: The average, a UFL expression in the restrictions of ``w``.
        """
        kappa = self.kappa
        weight_plus = kappa("-") / (kappa("+") + kappa("-"))
        weight_minus = kappa("+") / (kappa("+") + kappa("-"))
        return weight_plus * kappa("+") * ufl.grad(w)("+") + (
            weight_minus * kappa("-") * ufl.grad(w)("-")
        )

    def solve(
        self, *, source: ufl.core.expr.Expr, boundary_value: ufl.core.expr.Expr
    ) -> Solution:
        """
        Solve the problem.

        :param source: The right-hand side ``f``, a UFL expression on the mesh.
        :param boundary_value: The boundary datum ``g``, a UFL expression on the mesh,
            imposed weakly.
        :returns: The solution and the matrix that was factorised.
        """
        trial = ufl.TrialFunction(self.space)
        test = ufl.TestFunction(self.space)
        mesh = self.space.mesh
        normal = ufl.FacetNormal(mesh)
        diameter = ufl.CellDiameter(mesh)
        kappa = self.kappa

        facet_kappa = 2.0 * kappa("+") * kappa("-") / (kappa("+") + kappa("-"))
        facet_size = ufl.avg(diameter)

        penalty = self.PENALTY
        bilinear = (
            ufl.inner(kappa * ufl.grad(trial), ufl.grad(test)) * ufl.dx
            - ufl.inner(self._average_flux(trial), ufl.jump(test, normal)) * ufl.dS
            - ufl.inner(self._average_flux(test), ufl.jump(trial, normal)) * ufl.dS
            + penalty
            * facet_kappa
            / facet_size
            * ufl.jump(trial)
            * ufl.jump(test)
            * ufl.dS
            - ufl.inner(kappa * ufl.grad(trial), normal) * test * ufl.ds
            - ufl.inner(kappa * ufl.grad(test), normal) * trial * ufl.ds
            + penalty * kappa / diameter * trial * test * ufl.ds
        )
        linear = (
            source * test * ufl.dx
            - ufl.inner(kappa * ufl.grad(test), normal) * boundary_value * ufl.ds
            + penalty * kappa / diameter * boundary_value * test * ufl.ds
        )

        problem = dolfinx.fem.petsc.LinearProblem(
            bilinear,
            linear,
            petsc_options_prefix=self.PETSC_PREFIX,
            petsc_options=self.PETSC_OPTIONS,
        )
        function = problem.solve()
        indptr, indices, data = problem.A.getValuesCSR()
        matrix = scipy.sparse.csr_matrix(
            (data, indices, indptr), shape=problem.A.getSize()
        )
        return self.Solution(function=function, matrix=matrix)
