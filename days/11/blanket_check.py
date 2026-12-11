import math
import sys
from dataclasses import dataclass
from typing import ClassVar

import dolfinx.fem
import dolfinx.mesh
import numpy as np
import ufl
from numpy.typing import NDArray

from blanket_solver import BlanketSolver


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
# housestyle: ignore[dataclass-unvalidated] any space and nodal arrays of its size fit
class BlanketCheck:
    """
    The checks that a wrong blanket must fail before its figure is written.

    The residual ``r = K u - F`` of the weak form is assembled here, from forms written
    afresh and not taken from the solver: ``K`` the stiffness matrix, ``F_i`` the
    integral of ``f φ_i`` with ``f = -c``, and ``m_i`` the integral of ``φ_i``, the
    lumped mass of node ``i``. ``r`` is a force. The quotient ``r_i / m_i`` is a load
    density, in the units of ``f``: at a free node ``-Δu = f``, so it is zero there. The
    boundary nodes carry the reaction of the Dirichlet condition and are left out of
    the sign and the scale check; the feasibility and the rim check cover every
    boundary node.

    Feasibility, rim and sign: ``u_i >= ψ_i - δ_u`` at every node, ``|u_i - H| <= δ_u``
    at every boundary node, and ``r_i / m_i >= -δ_f`` at every interior contact node, a
    node with ``u_i - ψ_i <= δ_u``. Where the blanket rests on the obstacle, the
    obstacle pushes up and never pulls. Lengths are compared with lengths and loads
    with loads. The rim check holds the boundary values, which no other check holds to
    the height ``H`` that was asked for: a blanket pinned at another height solves its
    own problem and passes the rest.

    Scale: ``|r_i| / m_i <= δ_f`` at every interior free node, a node with
    ``u_i - ψ_i > δ_u``.
    A free node has no contact force, so this holds the stiffness form and the load of
    the solver to account against the ones assembled here: a load or a form scaled by
    ``1 + s`` makes the quotient ``s c`` at every free node, and ``s`` of 1e-3 is far
    above ``δ_f``. The feasibility check cannot see a scale, for the obstacle holds the
    blanket up whatever the load.

    The derivation of ``δ_f``. Write ``g`` for the residual of the solver, ``K u`` minus
    the load vector of its weak form. At convergence the 2-norm of ``g`` over the
    inactive nodes is at most ``SNES_ATOL``, and a node is inactive unless
    ``u_i - ψ_i`` is at most ``VI_ZERO_TOLERANCE`` and ``g_i > 0`` (PETSc 3.25
    ``vi.c``, functions ``SNESVIGetActiveSetIS`` and ``SNESVIComputeInactiveSetFnorm``,
    read at that version), so every inactive node has ``|g_i| <= SNES_ATOL``. A free
    node has ``u_i - ψ_i > δ_u >= VI_ZERO_TOLERANCE``, so it is inactive. A contact
    node is active, with ``g_i > 0``, or inactive, with ``|g_i| <= SNES_ATOL``: either
    way ``g_i >= -SNES_ATOL``. The residual ``r`` here differs from ``g`` by the
    rounding ``e`` of two assemblies, and by nothing else: both integrate the same P1
    forms exactly, and ``u`` is the final iterate of the solver, boundary values
    included. Hence ``r_i >= -(SNES_ATOL + e)`` at a contact node and
    ``|r_i| <= SNES_ATOL + e`` at a free node. Dividing by ``m_i >= m_min``, the
    smallest lumped mass of an interior node, gives ``δ_f = (SNES_ATOL + e) / m_min``.
    The linear tolerances of the solver do not enter: the stopping test evaluates ``g``
    afresh at the iterate. The rounding is
    ``e = ROUNDING_FACTOR eps max_i (|K| |u| + |F|)_i``: the sum of the absolute terms
    of a row, as in the bound for a recursive sum, with the number of terms absorbed
    into the heuristic factor.

    The derivation of ``δ_u``. The solver projects every iterate onto ``u >= ψ`` with
    ``ψ`` as its lower bound, so feasibility holds exactly: the difference of a number
    and a bound it is not below is never negative in floating point. But ``δ_u`` also
    splits the nodes: a node the check calls free must be one PETSc calls inactive,
    that is ``u_i - ψ_i > VI_ZERO_TOLERANCE`` in PETSc's own comparison, so ``δ_u``
    needs ``VI_ZERO_TOLERANCE`` plus a margin for the rounding of the two comparisons.
    So ``δ_u = VI_ZERO_TOLERANCE + ROUNDING_FACTOR eps H``, the factor a heuristic. The
    same value is the slack of the feasibility check, which is therefore looser than
    the projection needs by about ``VI_ZERO_TOLERANCE``: a shared value, not a derived
    need of that check. It is also the slack of the rim check, a length like the
    other: the solver sets the boundary values exactly, so that check is looser than
    the solver needs, and what it is built to see is a rim height that is wrong.

    Precision contract: everything is ``float64``, and no fast-math flag is set. The
    mesh and the solver are serial, as ``BlanketSolver`` is.
    """

    EPSILON: ClassVar[float] = sys.float_info.epsilon
    """The machine epsilon of ``float64``, the unit of the rounding terms."""

    ROUNDING_FACTOR: ClassVar[float] = 32.0
    """The factor on ``eps`` for the rounding of ``r`` and ``u``; a heuristic."""

    SCALE_RESOLUTION: ClassVar[float] = 1e-3
    """
    The relative change of the load that the scale check must see.

    The break it is built to catch is a load scaled by 1.001, which moves ``r_i / m_i``
    by 1e-3 of ``c`` at a free node.
    """

    RESOLUTION_MARGIN: ClassVar[float] = 10.0
    """
    The factor between ``δ_f`` and the change that the scale check must see.

    A heuristic: a decade, so that pass and break are separated by more than luck.
    """

    space: dolfinx.fem.FunctionSpace
    """The P1 Lagrange space of the solution."""

    solution: dolfinx.fem.Function
    """The solution ``u`` in ``space``."""

    obstacle: NDArray[np.float64]
    """The nodal values of ``ψ``, in the order of the dofs of ``space``."""

    rim_height: float
    """The height ``H`` of the blanket on the boundary."""

    load: float
    """The weight ``c`` of the snow, so that ``f = -c``."""

    @dataclass(frozen=True, slots=True, kw_only=True, eq=False)
    class Result:
        """What the checks measured, and what they allowed."""

        contact: NDArray[np.bool_]
        """Whether each node is a contact node, ``u_i - ψ_i <= δ_u``, boundary too."""

        shortfall: float
        """The largest ``ψ_i - u_i`` over the nodes, negative where ``u`` is above."""

        rim_error: float
        """The largest ``|u_i - H|`` over the boundary nodes."""

        pull: float
        """The largest ``-r_i / m_i`` over the interior contact nodes."""

        imbalance: float
        """The largest ``|r_i| / m_i`` over the interior free nodes."""

        allowed_length: float
        """The bound ``δ_u``."""

        allowed_load: float
        """The bound ``δ_f``."""

        def __post_init__(self) -> None:
            """
            Refuse a record that no run of the checks could have produced.

            :raises ValueError: If ``contact`` is not one-dimensional, if a measured
                value is not finite, or if an allowed value is not finite and positive.
            """
            if self.contact.ndim != 1:
                raise ValueError(f"contact must be 1D, got shape {self.contact.shape}")
            measured = (self.shortfall, self.rim_error, self.pull, self.imbalance)
            if not all(math.isfinite(value) for value in measured):
                raise ValueError(f"the measured values must be finite, got {measured}")
            allowed = (self.allowed_length, self.allowed_load)
            if not all(math.isfinite(value) and value > 0.0 for value in allowed):
                raise ValueError(
                    f"the allowed values must be finite and positive, got {allowed}"
                )

    @dataclass(frozen=True, slots=True, kw_only=True, eq=False)
    class Residual:
        """The residual of the weak form at the solution, assembled for the checks."""

        gap: NDArray[np.float64]
        """``u_i - ψ_i`` at every node."""

        density: NDArray[np.float64]
        """``r_i / m_i`` at every node; the entries of the boundary nodes are unused."""

        interior: NDArray[np.bool_]
        """Whether each node is off the boundary."""

        delta_u: float
        """The bound ``δ_u`` on lengths."""

        delta_f: float
        """The bound ``δ_f`` on load densities."""

        def __post_init__(self) -> None:
            """
            Refuse arrays of different shapes and a bound that is not positive.

            :raises ValueError: If ``gap``, ``density`` and ``interior`` are not
                one-dimensional of one length, or if a bound is not finite and positive.
            """
            shapes = (self.gap.shape, self.density.shape, self.interior.shape)
            if len(self.gap.shape) != 1 or len(set(shapes)) != 1:
                raise ValueError(f"gap, density and interior must be 1D, got {shapes}")
            bounds = (self.delta_u, self.delta_f)
            if not all(math.isfinite(value) and value > 0.0 for value in bounds):
                raise ValueError(
                    f"the bounds must be finite and positive, got {bounds}"
                )

    def run(self) -> Result:
        """
        Run the checks on the solution.

        :returns: What was measured and what was allowed.
        :raises RuntimeError: If ``δ_f`` is not below the change of load that the scale
            check must see, if no interior node is in contact or none is free, so that a
            check would pass with nothing to test, or if a check fails; the message
            names the measured and the allowed value.
        """
        residual = self._residual()
        contact = residual.gap <= residual.delta_u
        free_nodes = residual.interior & ~contact
        contact_nodes = residual.interior & contact
        if not (contact_nodes.any() and free_nodes.any()):
            raise RuntimeError(
                "the checks have nothing to test: "
                f"{int(contact_nodes.sum())} interior contact nodes and "
                f"{int(free_nodes.sum())} interior free nodes"
            )

        shortfall = float(np.max(-residual.gap))
        # Written as a negation, so that a NaN fails the check.
        if not shortfall <= residual.delta_u:
            raise RuntimeError(
                "feasibility check failed: the blanket is below the obstacle by "
                f"{shortfall:.3e}, the allowed length is {residual.delta_u:.3e}"
            )
        rim_error = float(
            np.max(np.abs(self.solution.x.array[~residual.interior] - self.rim_height))
        )
        if not rim_error <= residual.delta_u:
            raise RuntimeError(
                "rim check failed: the blanket is off the rim height by "
                f"{rim_error:.3e} at a boundary node, the allowed length is "
                f"{residual.delta_u:.3e}"
            )
        pull = float(np.max(-residual.density[contact_nodes]))
        if not pull <= residual.delta_f:
            raise RuntimeError(
                "sign check failed: the obstacle pulls the blanket with a load "
                f"density of {pull:.3e}, the allowed density is {residual.delta_f:.3e}"
            )
        imbalance = float(np.max(np.abs(residual.density[free_nodes])))
        if not imbalance <= residual.delta_f:
            raise RuntimeError(
                "scale check failed: the free blanket misses the equation by a load "
                f"density of {imbalance:.3e}, the allowed density is "
                f"{residual.delta_f:.3e}"
            )
        return self.Result(
            contact=contact,
            shortfall=shortfall,
            rim_error=rim_error,
            pull=pull,
            imbalance=imbalance,
            allowed_length=residual.delta_u,
            allowed_load=residual.delta_f,
        )

    def _residual(self) -> Residual:
        """
        Assemble the residual, the lumped masses and the bounds of the checks.

        :returns: The gap, the load density and the bounds.
        :raises RuntimeError: If ``δ_f`` is not below ``SCALE_RESOLUTION c`` by
            ``RESOLUTION_MARGIN``, which also catches a NaN. The warrant is that a
            looser ``BlanketSolver.SNES_ATOL``, a finer mesh or a solution that is not
            finite each make ``δ_f`` grow past what the scale check must see.
        """
        mesh = self.space.mesh
        trial = ufl.TrialFunction(self.space)
        test = ufl.TestFunction(self.space)
        stiffness = dolfinx.fem.assemble_matrix(
            dolfinx.fem.form(ufl.inner(ufl.grad(trial), ufl.grad(test)) * ufl.dx)
        ).to_scipy()
        load_vector = dolfinx.fem.assemble_vector(
            dolfinx.fem.form(
                ufl.inner(
                    dolfinx.fem.Constant(mesh, dolfinx.default_scalar_type(-self.load)),
                    test,
                )
                * ufl.dx
            )
        ).array
        mass = dolfinx.fem.assemble_vector(dolfinx.fem.form(test * ufl.dx)).array

        facet_dim = mesh.topology.dim - 1
        mesh.topology.create_connectivity(facet_dim, mesh.topology.dim)
        boundary = dolfinx.fem.locate_dofs_topological(
            self.space, facet_dim, dolfinx.mesh.exterior_facet_indices(mesh.topology)
        )
        interior = np.ones(self.space.dofmap.index_map.size_local, dtype=bool)
        interior[boundary] = False

        values = self.solution.x.array
        residual = stiffness @ values - load_vector
        e_round = (
            self.ROUNDING_FACTOR
            * self.EPSILON
            * float(np.max(abs(stiffness) @ np.abs(values) + np.abs(load_vector)))
        )
        delta_f = (BlanketSolver.SNES_ATOL + e_round) / float(np.min(mass[interior]))
        delta_u = (
            BlanketSolver.VI_ZERO_TOLERANCE
            + self.ROUNDING_FACTOR * self.EPSILON * self.rim_height
        )
        # The bound must lie below the change it has to see; a NaN fails.
        if not delta_f * self.RESOLUTION_MARGIN < self.SCALE_RESOLUTION * self.load:
            raise RuntimeError(
                f"the allowed load density {delta_f:.3e} is not below "
                f"{self.SCALE_RESOLUTION * self.load / self.RESOLUTION_MARGIN:.3e}, "
                "so the scale check could not see a load scaled by 1.001"
            )
        return self.Residual(
            gap=values - self.obstacle,
            density=residual / mass,
            interior=interior,
            delta_u=delta_u,
            delta_f=delta_f,
        )
