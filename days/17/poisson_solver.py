import sys
from dataclasses import dataclass
from typing import ClassVar, Self

import dolfinx.fem
import dolfinx.fem.petsc
import dolfinx.mesh
import ufl


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
# housestyle: ignore[dataclass-unvalidated] any function space on a mesh is legal
class PoissonSolver:
    """
    Solve ``-∇·(A ∇u) = f`` on the unit square with ``u = 0`` on its boundary.

    The discretisation is P1 Lagrange, and ``A`` is any symmetric positive definite
    matrix field given as a UFL expression: ``a I`` for the fine problem and a
    constant matrix for the homogenised one. The linear system is solved by a direct
    LU factorisation, in serial.
    """

    PETSC_PREFIX: ClassVar[str] = "day17_poisson_"
    """The options prefix of the PETSc objects of one solve."""

    PETSC_OPTIONS: ClassVar[dict[str, str | bool]] = {
        "ksp_type": "preonly",
        "pc_type": "lu",
        "ksp_error_if_not_converged": True,
    }
    """Direct LU, with an error if PETSc reports a failed solve; no iteration runs."""

    EPSILON: ClassVar[float] = sys.float_info.epsilon
    """The machine epsilon of ``float64``, the unit of the rounding terms."""

    QUADRATURE_DEGREE: ClassVar[int] = 4
    """
    The degree of the quadrature of the load, and of every check that reads it.

    A choice: the source is smooth and wide against the cells, and the checks need
    only the same rule as the load, not an exact one.
    """

    BACKWARD_ERROR_FACTOR: ClassVar[float] = 10.0
    """
    The factor ``c`` in the backward errors ``‖ΔK‖ ≤ c ε ‖K‖`` and ``‖Δb‖ ≤ c ε ‖b‖``.

    A heuristic: 10 is a round margin with no bound behind it, since LU errors follow
    the factors, which fill-in makes denser than the matrix.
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

    @property
    def measure(self) -> ufl.Measure:
        """The measure ``dx`` of the load, with the ``QUADRATURE_DEGREE`` of the day."""
        return ufl.Measure(
            "dx",
            domain=self.space.mesh,
            metadata={"quadrature_degree": self.QUADRATURE_DEGREE},
        )

    def solve(
        self, *, coefficient: ufl.core.expr.Expr, source: ufl.core.expr.Expr
    ) -> dolfinx.fem.Function:
        """
        Solve the problem.

        :param coefficient: The matrix field ``A``, a UFL expression of shape
            ``(2, 2)``.
        :param source: The right-hand side ``f``, a UFL expression on the mesh.
        :returns: The solution in the space of the solver.
        """
        mesh = self.space.mesh
        facet_dim = mesh.topology.dim - 1
        mesh.topology.create_connectivity(facet_dim, mesh.topology.dim)
        facets = dolfinx.mesh.exterior_facet_indices(mesh.topology)
        dofs = dolfinx.fem.locate_dofs_topological(self.space, facet_dim, facets)
        zero = dolfinx.fem.Function(self.space)

        trial = ufl.TrialFunction(self.space)
        test = ufl.TestFunction(self.space)
        problem = dolfinx.fem.petsc.LinearProblem(
            ufl.inner(coefficient * ufl.grad(trial), ufl.grad(test)) * ufl.dx,
            ufl.inner(source, test) * self.measure,
            bcs=[dolfinx.fem.dirichletbc(zero, dofs)],
            petsc_options_prefix=self.PETSC_PREFIX,
            petsc_options=self.PETSC_OPTIONS,
        )
        return problem.solve()

    @staticmethod
    def distance(first: dolfinx.fem.Function, second: dolfinx.fem.Function) -> float:
        """
        Return the relative ``L²`` distance ``‖first - second‖ / ‖second‖``.

        :param first: The function that is compared.
        :param second: The function that is the reference, not zero.
        :returns: The relative distance.
        """
        difference = float(
            dolfinx.fem.assemble_scalar(
                dolfinx.fem.form((first - second) ** 2 * ufl.dx)
            )
        )
        reference = float(
            dolfinx.fem.assemble_scalar(dolfinx.fem.form(second**2 * ufl.dx))
        )
        return (difference / reference) ** 0.5
