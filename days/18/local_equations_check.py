from dataclasses import dataclass

import numpy as np
import scipy.sparse
import scipy.sparse.linalg

from dolfinx_system import DolfinxSystem
from msfem_solver import MsfemSolver
from multiscale_mesh import MultiscaleMesh


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class LocalEquationsCheck:
    """
    The local equations: ``A φ_i`` vanishes at every fine node off the coarse edges.

    Each ``φ_i`` solves ``-∇·(a ∇φ) = 0`` inside every coarse triangle, so for the fine
    stiffness matrix ``A`` the vector ``A φ_i`` is zero at every node that is not on a
    coarse edge: such a node has all its fine triangles inside one coarse triangle. The
    check takes ``A`` from ``DolfinxSystem``, that is assembled afresh with its own
    evaluation of the coefficient, so a local problem solved with another coefficient
    leaves a residual: a missing snowflake, for example, leaves a flux jump at every
    node of its outline, wherever the basis function is not constant across it. The
    other checks cannot see this, since they hold for the basis functions of any
    coefficient.

    The allowed value for ``φ_i`` is ``2 c ε ‖A‖₁ ‖φ_i‖₂``, which is below ``1e-4`` of
    ``‖A‖₁ ‖φ_i‖₂`` for every parameter, since ``2 c ε`` does not depend on any: the
    check is valid over the whole range of ``Parameters``. It can fail on a wrong
    solver wherever a local coefficient differs from the true one, which the
    parameters keep at a contrast of at least 10 and at least one snowflake. A NaN in
    ``φ_i`` or in ``A`` fails it.
    """

    @dataclass(frozen=True, slots=True, kw_only=True)
    class Result:
        """The outcome of the check of the local equations."""

        measured: float
        """The 2-norm of ``A φ_i`` off the coarse edges, at the worst vertex."""

        allowed: float
        """The allowed value for that vertex."""

        vertex: int
        """The coarse vertex ``i`` of the largest ratio of measured to allowed."""

    def verify(
        self,
        *,
        system: DolfinxSystem,
        basis: scipy.sparse.csr_matrix,
        mesh: MultiscaleMesh,
    ) -> Result:
        """
        Compare ``A φ_i`` off the coarse edges with the allowed value for each ``i``.

        The computed local function ``x`` solves ``(A_II + ΔA) x = b + Δb`` with
        ``‖ΔA‖₂ ≤ c ε ‖A_II‖₂`` and ``‖Δb‖₂ ≤ c ε ‖b‖₂``, ``c`` the
        ``MsfemSolver.BACKWARD_ERROR_FACTOR`` and ``ε`` the machine epsilon. So the
        residual of the local equation is ``Δb - ΔA x``. Here ``b = -A_IB hat``, so
        ``‖b‖₂ ≤ ‖A‖₂ ‖hat‖₂``, and the residual is at most
        ``c ε ‖A‖₂ (‖x‖₂ + ‖hat‖₂)``, which is at most ``√2 c ε ‖A‖₂ ‖φ^T‖₂`` over the
        nodes of the triangle. The residuals off the coarse edges of the triangles of
        a vertex have disjoint nodes, and the norms ``‖φ^T‖₂`` of the triangles add up
        in squares to at most twice ``‖φ‖₂²``, as a node on an edge lies in two
        triangles and a vertex in up to six, which is only a few nodes against all of
        them. That gives ``2 c ε ‖A‖₂ ‖φ‖₂``, with the 2-norm of the symmetric matrix
        at most its 1-norm. The rounding of the two assemblies, which agree in every
        entry up to a few ``ε``, stays in the heuristic ``c``. The result does not
        depend on the condition number: it bounds a residual and not an error.

        Every vertex is tested. A comparison with a NaN is false, so a NaN fails; a
        ``φ_i`` with an infinite entry, or a norm that overflows, makes the allowed
        value infinite and the residual infinite or not, so a finite allowed value is
        required too. The vertex named in the error is the first with a NaN residual
        or a non-finite allowed value, else the one where the residual most exceeds
        its allowed value. A zero ``φ_i`` solves the equations and passes here: the
        partition of unity check refuses it.

        :param system: The fine matrices, assembled by DOLFINx.
        :param basis: The glued basis functions as columns, shape
            ``(fine nodes, coarse vertices)``.
        :param mesh: The meshes of the unit square.
        :returns: The measured and the allowed value of the vertex with the largest
            ratio of the two.
        :raises RuntimeError: If ``A φ_i`` off the coarse edges is above the allowed
            value for some ``i``, or is NaN, or an allowed value is not finite.
        """
        free = ~mesh.coarse_edge_nodes
        residual = (system.stiffness @ basis).tocsr()[free]
        measured = np.sqrt(np.asarray(residual.multiply(residual).sum(axis=0)).ravel())
        allowed = (
            2.0
            * MsfemSolver.BACKWARD_ERROR_FACTOR
            * MsfemSolver.EPSILON
            * float(scipy.sparse.linalg.norm(system.stiffness, 1))
            * np.sqrt(np.asarray(basis.multiply(basis).sum(axis=0)).ravel())
        )

        # Every vertex is tested, and a non-finite bound fails (see the docstring). The
        # vertex named is not chosen by a ratio: for a zero ``φ_i`` it is 0 / 0 = NaN,
        # which argmax returns first, and the residual 0 of that vertex passes.
        if not (np.all(measured <= allowed) and np.all(np.isfinite(allowed))):
            with np.errstate(invalid="ignore"):
                excess = np.where(np.isfinite(allowed), measured - allowed, np.inf)
            vertex = int(np.argmax(excess))
            raise RuntimeError(
                f"local equations check failed at coarse vertex {vertex}: the "
                f"residual of the local equations of its basis function is "
                f"{measured[vertex]:.3e} off the coarse edges, and the rounding "
                f"allows {allowed[vertex]:.3e}"
            )
        # Here every allowed value is finite and every residual is within it, so no
        # entry is NaN or infinite; a zero basis function has the allowed value 0.
        vertex = int(np.argmax(measured / np.where(allowed > 0.0, allowed, 1.0)))
        return self.Result(
            measured=float(measured[vertex]),
            allowed=float(allowed[vertex]),
            vertex=vertex,
        )
