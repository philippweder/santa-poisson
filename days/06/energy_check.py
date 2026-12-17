from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from garland_source import GarlandSource
from linear_system import LinearSystem
from poisson_solution import PoissonSolution


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
# housestyle: ignore[dataclass-unvalidated] any solution and its system are legal
class EnergyCheck:
    """
    The scale check: the energy of the solution equals the work of the source.

    Testing the discrete equation with ``u_h`` itself gives ``uᵀ K u = uᵀ M f``, with
    ``K`` and ``M`` the stiffness and mass matrix and ``f`` the source at the nodes.
    Both sides are computed from ``LinearSystem``, which shares no code with the solver.
    If the load or the solution is off by a factor ``c``, the two sides differ by that
    factor.

    Valid range. The allowed value grows with the number of nodes; a check whose allowed
    value passes ``MAX_ALLOWED`` raises instead of passing blindly. Over the widths and
    tolerances that ``Parameters`` accepts, it was observed, not proved, to stay below.
    """

    ROUNDING_FACTOR: ClassVar[float] = 100.0
    """
    The safety factor in front of the rounding estimate, a heuristic.

    It stands for the growth of the LU factors and the rounding of the matrix entries,
    for which no sharp bound is at hand.
    """

    MAX_ALLOWED: ClassVar[float] = 1e-6
    """
    The largest allowed value that still means something; a policy choice.

    It is far below ``1e-3``, so a scale wrong by a thousandth fails.
    """

    solution: PoissonSolution
    """The solution of the day."""

    system: LinearSystem
    """The matrices on its mesh, in its numbering."""

    source: GarlandSource
    """The heat source."""

    def verify(self) -> float:
        """
        Compare the energy with the work of the source.

        LU leaves a residual ``r`` of size about ``ε ‖K‖ ‖u‖``. The two sides differ by
        ``uᵀ r``, at most ``‖u‖ ‖r‖``, so relative to the energy by about
        ``ε ‖K‖ ‖u‖² / (uᵀ K u)``. The check allows ``ROUNDING_FACTOR`` times that.

        :returns: The relative difference.
        :raises RuntimeError: If the difference exceeds the allowed value, or the
            allowed value exceeds ``MAX_ALLOWED``, as for the zero solution.
        """
        values = self.solution.values
        energy = float(values @ (self.system.stiffness @ values))
        work = float(values @ (self.system.mass @ self.source(self.solution.points)))
        if not energy > 0.0:
            raise RuntimeError(f"energy check failed: the energy is {energy:.3e}")

        rounding = float(np.finfo(np.float64).eps) * self.system.stiffness_norm
        allowed = self.ROUNDING_FACTOR * rounding * float(values @ values) / energy
        if not allowed <= self.MAX_ALLOWED:
            raise RuntimeError(
                f"energy check failed: the allowed value {allowed:.3e} is above "
                f"{self.MAX_ALLOWED:.0e}, so the check would see nothing"
            )
        error = abs(energy - work) / energy
        # Written as a negation, so that a NaN fails the check.
        if not error <= allowed:
            raise RuntimeError(
                f"energy check failed: energy and work differ by {error:.3e} relative "
                f"to the energy, the allowed value is {allowed:.3e}"
            )
        return error
