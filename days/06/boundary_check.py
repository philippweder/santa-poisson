from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from linear_system import LinearSystem
from poisson_solution import PoissonSolution


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
# housestyle: ignore[dataclass-unvalidated] any solution and its system are legal
class BoundaryCheck:
    """
    The imposed condition: the solution is zero on the edge of the tree.

    The boundary nodes come from the triangles alone (``LinearSystem.boundary``), not
    from the facets on which the solver imposes the condition, so a part of the edge
    that the solver leaves free is seen. This holds for every mesh.
    """

    ALLOWED: ClassVar[float] = 0.0
    """
    The largest absolute value on the boundary: exactly 0.

    dolfinx replaces the row of a boundary node by a row of the identity and its load by
    the value 0, so the solve only meets exact zeros there.
    """

    solution: PoissonSolution
    """The solution of the day."""

    system: LinearSystem
    """The matrices on its mesh, in its numbering."""

    def verify(self) -> float:
        """
        Measure the solution on the boundary.

        :returns: The largest absolute value at a boundary node.
        :raises RuntimeError: If it exceeds ``ALLOWED``.
        """
        largest = float(np.max(np.abs(self.solution.values[self.system.boundary])))
        # Written as a negation, so that a NaN fails the check.
        if not largest <= self.ALLOWED:
            raise RuntimeError(
                f"boundary check failed: the largest |u| on the boundary is "
                f"{largest:.3e}, the allowed value is {self.ALLOWED:.1f}"
            )
        return largest
