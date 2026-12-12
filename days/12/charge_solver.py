from dataclasses import dataclass
from typing import ClassVar

import bempp_cl.api
import numpy as np
from bempp_cl.api.linalg import gmres
from numpy.typing import NDArray

from advent.solids.surface_mesh import SurfaceMesh


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
# housestyle: ignore[dataclass-unvalidated] bempp checks the grid it is given
class ChargeSolver:
    """
    The charge on a conductor held at potential 1, by the boundary element method.

    The surface charge density ``sigma`` of a closed conducting surface ``Γ`` at
    potential 1 solves the integral equation ``∫ sigma(y) / (4π |x - y|) ds_y = 1``
    for ``x`` on ``Γ``. It is solved by the Galerkin method on piecewise constants, one
    value per triangle, with the Laplace single layer operator of bempp-cl, whose
    kernel is ``1 / (4π |x - y|)``, and bempp's GMRES on the weak form. The weak
    form is symmetric positive definite up to the quadrature error of its assembly;
    GMRES needs no symmetry, so that error does not break it. The cap
    ``MAX_STEPS`` is what ends the loop. The load is the constant function 1, which
    piecewise constants hold exactly.
    The total charge is ``Q = ∫ sigma ds``, the capacitance of the conductor, in units
    where the potential of a point charge ``q`` is ``q / (4π r)``.

    Precision contract: ``float64`` throughout, bempp's default; the matrix is assembled
    dense with bempp's default quadrature, whose error is part of the discretisation
    error and is not bounded here, so beyond that only the stopping tolerance of
    GMRES enters the error. The relative error of the coefficients is at most
    ``κ(A)`` times the relative residual at which GMRES stops, with ``κ`` the
    condition number of the weak form on piecewise constants, in the 2-norm, which
    grows as the edge length shrinks and is not computed here. See
    ``GMRES_TOLERANCE``.
    The step cap counts steps because bempp passes scipy a callback with no
    ``callback_type``, which scipy 1.18 reads as the legacy type, where ``maxiter``
    counts steps; if that default changes, ``maxiter`` counts restart cycles, and the
    cap grows by the factor ``RESTART``.
    """

    GMRES_TOLERANCE: ClassVar[float] = 1e-8
    """
    The relative residual ``‖b - A x‖ / ‖b‖`` at which GMRES stops, on the weak form.

    A heuristic: the stopping error is below ``CapacitanceCheck.RELATIVE_BOUND`` while
    ``κ`` of the weak form, not computed here, is below that bound over this value.
    """

    RESTART: ClassVar[int] = 20
    """The number of GMRES steps between restarts; the default of scipy, named here."""

    MAX_STEPS: ClassVar[int] = 1000
    """
    The most GMRES steps, counted over all restarts, before the solve is given up.

    A heuristic cap, well above what the meshes of this day need. Reaching it raises.
    The count depends on a scipy default, see the class docstring.
    """

    grid: bempp_cl.api.Grid
    """The closed triangle grid of the conductor."""

    @dataclass(frozen=True, slots=True, kw_only=True, eq=False)
    class Solution:
        """The charge on the conductor."""

        density: NDArray[np.float64]
        """The surface charge density, one value per triangle of the grid."""

        charge: float
        """The total charge ``∫ sigma ds``, which is the capacitance."""

        iterations: int
        """The GMRES steps that were taken."""

    @classmethod
    def on_surface(cls, surface: SurfaceMesh) -> "ChargeSolver":
        """
        Build the solver for a triangle mesh.

        :param surface: The closed triangle mesh of the conductor.
        :returns: A solver on the grid of the same triangles, in the same order.
        """
        return cls(
            grid=bempp_cl.api.Grid(
                np.ascontiguousarray(surface.points),
                np.ascontiguousarray(surface.triangles.T, dtype=np.uint32),
            )
        )

    def solve(self) -> Solution:
        """
        Solve for the charge density, and integrate it.

        :returns: The density, the total charge and the GMRES steps.
        :raises RuntimeError: If GMRES does not reach ``GMRES_TOLERANCE`` within
            ``MAX_STEPS``: scipy then returns a nonzero status, which it also does for
            a breakdown without convergence.
        """
        space = bempp_cl.api.function_space(self.grid, "DP", 0)
        operator = bempp_cl.api.operators.boundary.laplace.single_layer(
            space, space, space
        )
        potential = bempp_cl.api.GridFunction(
            space, coefficients=np.ones(space.global_dof_count)
        )
        density, info, iterations = gmres(
            operator,
            potential,
            tol=self.GMRES_TOLERANCE,
            restart=self.RESTART,
            maxiter=self.MAX_STEPS,
            return_iteration_count=True,
        )
        if info != 0:
            raise RuntimeError(
                f"GMRES did not converge: it returned {info} after {iterations} "
                f"steps, with the tolerance {self.GMRES_TOLERANCE:.1e}"
            )
        return self.Solution(
            density=np.array(density.coefficients, dtype=np.float64),
            charge=float(density.integrate()[0]),
            iterations=int(iterations),
        )
