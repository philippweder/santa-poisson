from dataclasses import dataclass
from typing import ClassVar, Self

import basix.ufl
import dolfinx.fem
import dolfinx.fem.petsc
import ufl

from candle_domain import CandleDomain


@dataclass(frozen=True, slots=True, kw_only=True)
# housestyle: ignore[dataclass-unvalidated] ``solve`` is the one constructor in use and
# fills every field from one solved system
class FluxSolution:
    """
    The mixed solution of ``sigma = -grad u``, ``div sigma = f`` on a candle domain.

    The flux ``sigma`` is in the lowest-order Raviart-Thomas space and ``u`` in the
    piecewise constants, so ``div sigma`` is piecewise constant too and the cell
    integral of ``div sigma`` equals that of ``f`` for every cell. ``u`` vanishes on the
    outer boundary, which the mixed form takes as a natural condition. ``f`` is
    ``SOURCE`` on the flame cells and 0 elsewhere.
    """

    SOURCE: ClassVar[float] = 1.0
    """The value of the source ``f`` on the flame cells."""

    RT_DEGREE: ClassVar[int] = 1
    """The degree of the Raviart-Thomas element in basix numbering: the lowest order."""

    domain: CandleDomain
    """The domain the problem is solved on."""

    sigma: dolfinx.fem.Function
    """The flux, in the Raviart-Thomas space."""

    u: dolfinx.fem.Function
    """The temperature, in the space of piecewise constants."""

    n_dofs: int
    """The number of unknowns of the block system: ``sigma`` and ``u`` together."""

    @classmethod
    def solve(cls, domain: CandleDomain) -> Self:
        """
        Solve the saddle-point system of the mixed form with one sparse LU.

        The system is ``(sigma, tau) - (u, div tau) = 0`` and
        ``-(div sigma, v) = -(f, v)`` for all test functions, which is symmetric.

        :param domain: The domain.
        :returns: The solution.
        :raises RuntimeError: If PETSc reports that the factorisation failed.
        """
        mesh = domain.mesh
        flux_element = basix.ufl.element("RT", mesh.basix_cell(), cls.RT_DEGREE)
        temperature_element = basix.ufl.element("DG", mesh.basix_cell(), 0)
        space = dolfinx.fem.functionspace(
            mesh, basix.ufl.mixed_element([flux_element, temperature_element])
        )
        sigma, u = ufl.TrialFunctions(space)
        tau, v = ufl.TestFunctions(space)
        dx = ufl.Measure("dx", domain=mesh, subdomain_data=domain.cell_tags)

        form = (ufl.inner(sigma, tau) - u * ufl.div(tau) - ufl.div(sigma) * v) * ufl.dx
        right_side = -cls.SOURCE * v * dx(CandleDomain.FLAME_TAG)
        # PETSc's own LU meets a zero pivot on this indefinite system and stops with
        # DIVERGED_PC_FAILED, so the factorisation package is named.
        problem = dolfinx.fem.petsc.LinearProblem(
            form,
            right_side,
            bcs=[],
            petsc_options={
                "ksp_type": "preonly",
                "pc_type": "lu",
                "pc_factor_mat_solver_type": "mumps",
            },
            petsc_options_prefix="candle_flux_",
        )
        solution = problem.solve()
        # LinearProblem returns the failed solve without raising.
        reason = problem.solver.getConvergedReason()
        if reason <= 0:
            raise RuntimeError(f"the LU factorisation failed, PETSc reason {reason}")

        return cls(
            domain=domain,
            sigma=solution.sub(0).collapse(),
            u=solution.sub(1).collapse(),
            n_dofs=space.dofmap.index_map.size_global * space.dofmap.index_map_bs,
        )
