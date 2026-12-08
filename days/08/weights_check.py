from dataclasses import dataclass
from typing import ClassVar

import dolfinx.fem
import dolfinx.fem.petsc
import dolfinx.mesh
import ufl

from sipg_solver import SipgSolver


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
# housestyle: ignore[dataclass-unvalidated] any coefficient on a mesh is legal
class WeightsCheck:
    """
    The weights check: SIPG and continuous P1 find the same peak temperature.

    The identities of ``ExactnessCheck`` and ``ScaleCheck`` hold whatever the weights
    ``ω`` of the average are, and the weights are the subject of the day. So this check
    solves the problem of the picture a second time, with continuous P1 on the same
    mesh and the same cell-wise coefficient, and compares the largest value of the two
    solutions. Both discretisations approximate the solution of the problem with that
    cell-wise coefficient, so on a mesh that resolves the stripes their peaks are close;
    on some meshes that ``Parameters`` allows they come close to the margin below.
    Swapped weights weigh the side with the large coefficient more, which moves the
    peak by many times the margin on the default mesh. On a mesh whose stripes are as
    wide as the cane the swap can pass, as few facets then separate different ``κ``;
    ``Parameters.MAX_STRIPE_FRACTION`` limits the stripe width for that reason. That
    limit is a heuristic, checked and not derived: with ``ω₊`` and ``ω₋`` exchanged in
    ``SipgSolver._average_flux``, this check failed on every pair of a grid of stripe
    widths from 0.02 to the limit and ratios of stripe width to mesh size from 4 to 14,
    mesh size not below 0.004, and it passed at some wider stripes. The limit is the
    top of that grid and not a located edge. Not run: a mesh size below 0.004, and a
    cane other than the default one.

    This is a comparison of two discretisations, not of a discretisation with an exact
    solution, so its margin is a heuristic and not a derived bound.
    """

    MARGIN: ClassVar[float] = 0.05
    """
    The largest relative difference of the two peaks, 5 %; a heuristic.

    The peaks differ by the discretisation error of each, not bounded here for a
    coefficient that jumps inside the mesh; swapped weights move them by far more.
    """

    PETSC_PREFIX: ClassVar[str] = "day08_cg_"
    """The options prefix of the PETSc objects of the continuous solve."""

    solver: SipgSolver
    """The solver of the picture."""

    @dataclass(frozen=True, slots=True, kw_only=True)
    class Result:
        """The outcome of the weights check."""

        sipg_peak: float
        """The largest nodal value of the SIPG solution."""

        continuous_peak: float
        """The largest nodal value of the continuous P1 solution."""

        allowed: float
        """The largest difference of the two peaks that the margin allows."""

    def verify(
        self, *, source: ufl.core.expr.Expr, solution: SipgSolver.Solution
    ) -> Result:
        """
        Solve with continuous P1 and compare the peak with that of ``solution``.

        The continuous problem is ``∫ κ ∇u·∇v dx = ∫ f v dx`` for ``v`` in P1 with
        ``v = 0`` on the boundary, and ``u = 0`` there. The allowed difference is
        ``MARGIN`` times the continuous peak.

        :param source: The source ``f``, as given to the SIPG solver.
        :param solution: The SIPG solution of the picture.
        :returns: The two peaks and the allowed difference.
        :raises RuntimeError: If the peaks differ by more than the allowed difference.
        """
        mesh = self.solver.space.mesh
        space = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
        facet_dim = mesh.topology.dim - 1
        mesh.topology.create_connectivity(facet_dim, mesh.topology.dim)
        boundary = dolfinx.fem.locate_dofs_topological(
            space,
            facet_dim,
            dolfinx.mesh.exterior_facet_indices(mesh.topology),
        )
        zero = dolfinx.fem.Function(space)
        problem = dolfinx.fem.petsc.LinearProblem(
            ufl.inner(
                self.solver.kappa * ufl.grad(ufl.TrialFunction(space)),
                ufl.grad(ufl.TestFunction(space)),
            )
            * ufl.dx,
            source * ufl.TestFunction(space) * ufl.dx,
            bcs=[dolfinx.fem.dirichletbc(zero, boundary)],
            petsc_options_prefix=self.PETSC_PREFIX,
            petsc_options=SipgSolver.PETSC_OPTIONS,
        )
        continuous_peak = float(problem.solve().x.array.max())
        sipg_peak = float(solution.function.x.array.max())

        allowed = self.MARGIN * continuous_peak
        # Written as a negation, so that a NaN peak fails the check.
        if not abs(sipg_peak - continuous_peak) <= allowed:
            raise RuntimeError(
                f"weights check failed: the SIPG peak is {sipg_peak:.6e}, the "
                f"continuous P1 peak is {continuous_peak:.6e}, and they may differ by "
                f"{allowed:.3e}"
            )
        return self.Result(
            sipg_peak=sipg_peak, continuous_peak=continuous_peak, allowed=allowed
        )
