from dataclasses import dataclass
from typing import ClassVar

import dolfinx.fem
import dolfinx.mesh
import numpy as np

from poisson_solver import PoissonSolver


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
# housestyle: ignore[dataclass-unvalidated] any solver is legal; the label is a message
class BoundaryCheck:
    """
    The check that a solution is zero at every node of the boundary of the sweater.

    The solver imposes ``u = 0`` there by eliminating the boundary unknowns, so a
    correct solve returns exactly 0 at those nodes. The check measures the largest
    ``|u_i|`` over them. It sees a boundary condition that was left out or imposed
    with another value, and nothing about the interior: a solution that is wrong
    inside and zero on the boundary passes, which the energy check and the exactness
    check of the laminate are for.

    The check can fail on a wrong solver and cannot fail on a right one over every
    mesh and contrast ``Parameters`` accepts: the allowed value is ``ROUNDING_FACTOR``
    times ``ε ‖u‖∞``, a relative ``ε`` of the largest value of the solution whatever
    the mesh and the contrast, and the solver writes exact zeros. A condition
    that was left out leaves boundary values that are not rounding-sized, which this
    allowed value is far below.
    """

    ROUNDING_FACTOR: ClassVar[float] = 1.0
    """
    The factor ``c`` on ``ε ‖u‖∞`` that is allowed at a boundary node; a heuristic.

    The solver writes exact zeros, so a nonzero value is a defect; the factor leaves
    room for a solver that imposes the condition with rounding.
    """

    solver: PoissonSolver
    """The solver, whose space holds the solutions that are checked."""

    label: str
    """The name of the problem, for the message of a failure."""

    @dataclass(frozen=True, slots=True, kw_only=True)
    class Result:
        """The outcome of the boundary check."""

        error: float
        """The largest ``|u_i|`` over the boundary nodes."""

        allowed: float
        """The largest value at a boundary node that the check allows."""

    def verify(self, solution: dolfinx.fem.Function) -> Result:
        """
        Measure ``solution`` at the boundary nodes and compare it with 0.

        The allowed value is ``ROUNDING_FACTOR ε ‖u‖∞``.

        :param solution: The solution, in the space of the solver.
        :returns: The largest boundary value and the allowed one.
        :raises RuntimeError: If a boundary value is above the allowed value.
        """
        mesh = self.solver.space.mesh
        facet_dim = mesh.topology.dim - 1
        mesh.topology.create_connectivity(facet_dim, mesh.topology.dim)
        boundary = dolfinx.fem.locate_dofs_topological(
            self.solver.space,
            facet_dim,
            dolfinx.mesh.exterior_facet_indices(mesh.topology),
        )

        values = solution.x.array
        error = float(np.max(np.abs(values[boundary])))
        allowed = (
            self.ROUNDING_FACTOR * PoissonSolver.EPSILON * float(np.max(np.abs(values)))
        )
        # Written as a negation, so that a NaN value fails the check.
        if not error <= allowed:
            raise RuntimeError(
                f"boundary check of the {self.label} problem failed: the solution is "
                f"{error:.3e} at a boundary node, the allowed value is {allowed:.3e}"
            )
        return self.Result(error=error, allowed=allowed)
