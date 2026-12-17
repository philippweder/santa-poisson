from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from numpy.typing import NDArray

from advent.shapes.triangle_mesh import TriangleMesh
from linear_system import LinearSystem
from poisson_solution import PoissonSolution


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
# housestyle: ignore[dataclass-unvalidated] any mesh and its system are legal
class PatchCheck:
    """
    The exactness check: the solver reproduces a linear function on the adapted mesh.

    A linear function solves ``-Δu = 0`` and lies in the space of linear elements, so
    with its own values on the boundary the solver returns it up to rounding, however
    stretched the triangles are. A hole in the mesh that the boundary condition does not
    see, or a wrong coefficient in the operator's shape, shows here.

    It is blind to the scale of the operator and of the load, which the energy check
    sees.

    Valid range. The allowed value grows with the number of nodes; a check whose allowed
    value passes ``MAX_ALLOWED`` raises instead of passing blindly. Over the widths and
    tolerances that ``Parameters`` accepts, it was observed, not proved, to stay below.
    """

    ROUNDING_FACTOR: ClassVar[float] = 100.0
    """
    The safety factor in front of ``ε κ``, a heuristic.

    It stands for the growth of the LU factors and the rounding of the matrix entries,
    for which no sharp bound is at hand.
    """

    MAX_ALLOWED: ClassVar[float] = 1e-6
    """The largest allowed value that still means something; a policy choice."""

    mesh: TriangleMesh
    """The adapted mesh."""

    system: LinearSystem
    """The matrices on the adapted mesh, in the numbering of the solution."""

    @staticmethod
    def _linear(points: NDArray[np.float64]) -> NDArray[np.float64]:
        """
        Evaluate the linear function, which depends on both coordinates.

        :param points: The points, the coordinates along the first axis.
        :returns: The values.
        """
        return 1.0 + 2.0 * points[0] - 3.0 * points[1]

    def verify(self) -> float:
        """
        Solve for the linear function and compare.

        LU returns the solution of a system whose matrix is off by a few ``ε ‖K‖``, so
        the relative error in the 2-norm is at most about ``ε κ``, with ``κ`` the
        condition number ``‖K‖ / λ_min`` of the interior stiffness matrix. The check
        allows ``ROUNDING_FACTOR ε κ``.

        :returns: The relative error in the 2-norm over the nodes.
        :raises RuntimeError: If the error exceeds the allowed value, or the allowed
            value exceeds ``MAX_ALLOWED``.
        """
        solution = PoissonSolution.solve(
            self.mesh,
            source=lambda x: np.zeros_like(x[0]),
            boundary_value=self._linear,
        )
        exact = self._linear(solution.points)
        error = float(np.linalg.norm(solution.values - exact) / np.linalg.norm(exact))
        condition = self.system.stiffness_norm / self.system.smallest_eigenvalue()
        allowed = self.ROUNDING_FACTOR * float(np.finfo(np.float64).eps) * condition
        if not allowed <= self.MAX_ALLOWED:
            raise RuntimeError(
                f"patch check failed: the allowed value {allowed:.3e} is above "
                f"{self.MAX_ALLOWED:.0e}, so the check would see nothing"
            )
        # Written as a negation, so that a NaN fails the check.
        if not error <= allowed:
            raise RuntimeError(
                f"patch check failed: the relative error is {error:.3e}, the allowed "
                f"value is {allowed:.3e}"
            )
        return error
