from dataclasses import dataclass
from typing import ClassVar, Self

import dolfinx.fem
import dolfinx.fem.petsc
import dolfinx.mesh
import numpy as np
import ufl
from numpy.typing import NDArray
from petsc4py import PETSc


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
# housestyle: ignore[dataclass-unvalidated] any function space on a mesh is legal
class BlanketSolver:
    """
    Solve the obstacle problem of the blanket in P1 elements with PETSc SNES.

    The blanket ``u`` solves ``-Δu = -c`` with ``u = H`` on the whole boundary and
    ``u >= ψ``, as the variational inequality of the nodal values: find ``u`` with
    ``u_i >= ψ_i`` and ``g_i(u) >= 0``, and ``g_i(u) = 0`` wherever ``u_i > ψ_i``, at
    every interior node, where ``g(u) = K u - b`` is the residual of the weak form and
    ``b`` its load vector. The boundary nodes carry the reaction of the Dirichlet
    condition, and the norm of ``g`` below is taken over interior rows. The solver is
    the reduced-space active-set Newton method ``vinewtonrsls``, with the bounds ``ψ``
    below and no bound above. The form is linear, so the active set settles after a
    number of steps that grows as the mesh is refined. The solve is serial.

    The tolerances. The stopping rule is the absolute 2-norm of ``g`` over the inactive
    nodes, at most ``SNES_ATOL``, with no relative or step test (``SNES_RTOL`` and
    ``SNES_STOL`` are zero), so a converged solve gives the bounds on ``g`` that
    ``BlanketCheck`` derives its allowed values from. ``g`` is a force of order
    ``c m_i`` at node ``i``, with ``m_i`` its lumped mass. ``SNES_ATOL`` is a heuristic
    choice between two limits. Above: the scale check must see a relative load change
    of ``BlanketCheck.SCALE_RESOLUTION``, which moves ``g_i`` by that fraction of
    ``c m_i``, and ``BlanketCheck`` refuses to run unless its allowed load density,
    about ``SNES_ATOL / m_min``, is ``BlanketCheck.RESOLUTION_MARGIN`` times below that
    change, so ``SNES_ATOL`` has to lie below ``SCALE_RESOLUTION c m_min`` over the
    margin, with ``m_min`` the smallest lumped mass of an interior node; a value above
    the limit is loud. Below:
    it has to lie above the rounding of ``g`` in the 2-norm, where the rounding of one
    entry is of order ``eps`` times the sum of the absolute terms of its row. The
    default lies between the two with room on both sides at every mesh size allowed.
    ``KSP_RTOL`` is the relative tolerance of each Newton step, a heuristic: it sets
    the iteration count and no bound on ``g``, since the stopping test evaluates ``g``
    afresh at the iterate, and a looser value also converges, in a few more steps.
    ``VI_ZERO_TOLERANCE`` is PETSc's own default, named because the checks lean on it.
    The two caps are heuristics, and a solve that reaches either raises.
    """

    PETSC_PREFIX: ClassVar[str] = "day11_"
    """The options prefix of the PETSc objects of one solve."""

    SNES_ATOL: ClassVar[float] = 1e-10
    """The stopping value of the 2-norm of ``g`` over the inactive nodes; see above."""

    SNES_RTOL: ClassVar[float] = 0.0
    """The relative stopping value: zero, so that only ``SNES_ATOL`` ends a solve."""

    SNES_STOL: ClassVar[float] = 0.0
    """The step-size stopping value: zero, since a small step bounds no residual."""

    SNES_MAX_IT: ClassVar[int] = 100
    """The cap on Newton steps; a heuristic, a few times the steps needed."""

    VI_ZERO_TOLERANCE: ClassVar[float] = 1e-8
    """The distance to a bound under which SNES counts a node as on it."""

    KSP_RTOL: ClassVar[float] = 1e-12
    """The relative tolerance of the linear solve of each Newton step; see above."""

    KSP_MAX_IT: ClassVar[int] = 2000
    """The cap on conjugate gradient steps per Newton step; a heuristic."""

    space: dolfinx.fem.FunctionSpace
    """The P1 Lagrange space on the mesh."""

    rim_height: float
    """The height ``H`` of the blanket on the whole boundary."""

    load: float
    """The weight ``c`` of the snow per area, so that ``f = -c``."""

    @dataclass(frozen=True, slots=True, kw_only=True, eq=False)
    class Solution:
        """The result of one solve."""

        function: dolfinx.fem.Function
        """The finite element solution ``u``."""

        iterations: int
        """The number of Newton steps."""

        def __post_init__(self) -> None:
            """
            Refuse a negative number of steps.

            :raises ValueError: If ``iterations`` is negative.
            """
            if self.iterations < 0:
                raise ValueError(
                    f"iterations must not be negative, got {self.iterations}"
                )

    @classmethod
    def on(cls, mesh: dolfinx.mesh.Mesh, *, rim_height: float, load: float) -> Self:
        """
        Return the solver on the triangles of ``mesh``.

        :param mesh: The mesh.
        :param rim_height: The height ``H`` of the blanket on the boundary.
        :param load: The weight ``c`` of the snow.
        :returns: The solver, in the space of P1 Lagrange elements on ``mesh``.
        """
        return cls(
            space=dolfinx.fem.functionspace(mesh, ("Lagrange", 1)),
            rim_height=rim_height,
            load=load,
        )

    def solve(self, obstacle: NDArray[np.float64]) -> Solution:
        """
        Solve the problem for the nodal values ``obstacle`` of ``ψ``.

        The iteration starts at the constant ``H``, which lies above every object.

        :param obstacle: The nodal values of ``ψ``, in the order of the dofs of the
            space.
        :returns: The solution and the number of Newton steps.
        :raises RuntimeError: If SNES stops for another reason than reaching
            ``SNES_ATOL`` in the norm of ``g``, or, as its subclass ``PETSc.Error``, if
            a linear solve fails to reach ``KSP_RTOL`` within ``KSP_MAX_IT`` steps.
        """
        mesh = self.space.mesh
        facet_dim = mesh.topology.dim - 1
        mesh.topology.create_connectivity(facet_dim, mesh.topology.dim)
        facets = dolfinx.mesh.exterior_facet_indices(mesh.topology)
        dofs = dolfinx.fem.locate_dofs_topological(self.space, facet_dim, facets)
        rim = dolfinx.fem.Function(self.space)
        rim.x.array[:] = self.rim_height
        function = dolfinx.fem.Function(self.space)
        function.x.array[:] = self.rim_height

        test = ufl.TestFunction(self.space)
        weak_form = (
            ufl.inner(ufl.grad(function), ufl.grad(test)) + self.load * test
        ) * ufl.dx
        problem = dolfinx.fem.petsc.NonlinearProblem(
            weak_form,
            function,
            bcs=[dolfinx.fem.dirichletbc(rim, dofs)],
            petsc_options_prefix=self.PETSC_PREFIX,
            petsc_options={
                "snes_type": "vinewtonrsls",
                "snes_atol": self.SNES_ATOL,
                "snes_rtol": self.SNES_RTOL,
                "snes_stol": self.SNES_STOL,
                "snes_max_it": self.SNES_MAX_IT,
                "snes_vi_zero_tolerance": self.VI_ZERO_TOLERANCE,
                "ksp_type": "cg",
                "pc_type": "icc",
                "ksp_rtol": self.KSP_RTOL,
                "ksp_max_it": self.KSP_MAX_IT,
                "ksp_error_if_not_converged": True,
            },
        )
        lower = problem.x.duplicate()
        lower.array[:] = obstacle
        upper = problem.x.duplicate()
        upper.set(PETSc.INFINITY)
        problem.solver.setVariableBounds(lower, upper)
        problem.solve()

        reason = problem.solver.getConvergedReason()
        if reason != PETSc.SNES.ConvergedReason.CONVERGED_FNORM_ABS:
            raise RuntimeError(
                "the obstacle solve did not reach its absolute tolerance "
                f"{self.SNES_ATOL:.1e}: SNES stopped with reason {reason} after "
                f"{problem.solver.getIterationNumber()} steps"
            )
        return self.Solution(
            function=function, iterations=int(problem.solver.getIterationNumber())
        )
