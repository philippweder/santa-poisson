import math
from dataclasses import dataclass

import numpy as np
import scipy.sparse
import scipy.sparse.linalg

from dolfinx_system import DolfinxSystem
from galerkin_check import GalerkinCheck
from msfem_solver import MsfemSolver
from multiscale_mesh import MultiscaleMesh


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class PartitionOfUnityCheck:
    """
    The exactness check: the basis functions sum to 1 on the fine mesh.

    The constant 1 solves the local equation in every coarse triangle, and its values
    on the edges are the sum of the three hat functions, which is 1. A solver that
    takes its boundary values from the hats and glues the triangles correctly
    therefore returns functions with ``Σ_i φ_i = 1``, up to the rounding of the local
    solves. The check fails if the boundary data of one hat is wrong or the gluing
    misses a node. It cannot see a coefficient that is wrong, which the check of the
    local equations owns, nor a scale, which the Galerkin check owns.

    The allowed value is a bound on a solution of the local problems with the data 1,
    derived in ``verify``. It is below ``MAX_ALLOWED_FRACTION`` of the size ``‖1‖₂``
    of what is guarded for every value ``Parameters`` accepts, which ``verify`` also
    checks on every run; the closed form is in ``verify``.
    """

    @dataclass(frozen=True, slots=True, kw_only=True)
    class Result:
        """The outcome of the exactness check."""

        measured: float
        """The 2-norm of ``Σ_i φ_i - 1`` over the fine nodes."""

        allowed: float
        """The largest norm that the rounding of the local solves explains."""

    def verify(
        self,
        *,
        system: DolfinxSystem,
        basis: scipy.sparse.csr_matrix,
        mesh: MultiscaleMesh,
    ) -> Result:
        """
        Compare ``Σ_i φ_i`` with 1 on the fine triangulation.

        On a coarse triangle ``T`` with interior block ``A_II`` and boundary block
        ``A_IB``, the exact rows of a stiffness matrix sum to 0, so the constant 1
        solves ``A_II x = -A_IB 1``. The computed sum ``s`` of the three local
        functions has the residual ``res`` of three local solves and the boundary data
        ``g = Σ hat``, with ``g - 1`` of a few ``ε``, so ``s - 1`` on the interior
        nodes is ``A_II⁻¹ (res - A_IB (g - 1))``. Three things bound it.

        First, ``res``: as in ``LocalEquationsCheck`` it is at most ``c ε ‖A‖₁`` times
        the norm of ``(x, hat)``, and ``g - 1`` enters the same way, so the three
        solves and the rounding of ``g`` go into ``c``. Over all triangles the squares
        of these norms add up to at most ``2 n`` for ``n`` fine nodes, each node
        counted once for each coarse triangle it lies in: the ``2 N²`` triangles have
        ``(r + 1) (r + 2) / 2`` nodes each, and ``N² (r² + 3 r + 2) ≤ 2 (N r + 1)²``
        for ``r ≥ 4``, since ``r² + 3 r + 2 ≤ 2 r²`` there; ``Parameters`` keeps ``r``
        above 33: an arm of ``MIN_CELLS_ACROSS_ARM = 2`` cells at the largest diameter.
        Each function lies between 0 and 1, by the maximum principle, which holds as
        the triangles are not obtuse, so ``‖x‖₂ ≤ √(n_T)``.

        Second, ``A_II⁻¹``. For ``v`` in the interior block, ``vᵀ A_II v ≥ a_min ∫
        |∇v|²`` with ``a_min`` the least coefficient, and the Dirichlet eigenvalue of a
        triangle is at least that of the square of its legs, ``2 π² / H²`` for the side
        ``H`` of a coarse square (domain monotonicity). Moreover ``∫ v² ≥ (h² / 4)
        ‖v‖₂²``: the element mass matrix of a triangle of area ``h² / 2`` has the least
        eigenvalue ``|T| / 12``, and every interior node lies in 6 triangles. With
        ``h = H / r`` this gives ``λ_min(A_II) ≥ a_min π² / (2 r²)``.

        So ``allowed = c ε ‖A‖₁ · 2 r² / (π² a_min) · √(2 n)``. As ``‖A‖₁ ≤ 12 a_max``
        (an element matrix has absolute row sums at most ``2 a``, and a node lies in 6
        triangles), the fraction of ``‖1‖₂ = √n`` is
        ``c ε · 12 a_max · 2 r² √2 / (π² a_min)``. It stays below ``1e-4`` for
        ``r ≤ 384``, which covers every refinement ``Parameters`` allows (at most 96, as
        ``MAX_FINE_CELLS`` is 384 and there are at least 4 coarse squares), and up to
        the contrast 1000 that it accepts. The factor ``c`` stays a heuristic.

        :param system: The fine matrices, assembled by DOLFINx; they give ``‖A‖₁`` and
            the least coefficient.
        :param basis: The glued basis functions as columns.
        :param mesh: The meshes of the unit square.
        :returns: The norm of the difference and the allowed norm.
        :raises RuntimeError: If the norm is above the allowed value or is NaN, or if
            the allowed value is not below ``MAX_ALLOWED_FRACTION`` of ``‖1‖₂``, so that
            it would let an error of the size of a hat pass.
        """
        count = mesh.node_count
        measured = float(
            np.linalg.norm(basis @ np.ones(mesh.coarse_node_count) - np.ones(count))
        )
        allowed = (
            MsfemSolver.BACKWARD_ERROR_FACTOR
            * MsfemSolver.EPSILON
            * float(scipy.sparse.linalg.norm(system.stiffness, 1))
            * 2.0
            * mesh.refinement**2
            / (math.pi**2 * system.lowest)
            * math.sqrt(2.0 * count)
        )

        # Written as a negation, so that a NaN bound fails too.
        if not allowed < GalerkinCheck.MAX_ALLOWED_FRACTION * math.sqrt(count):
            raise RuntimeError(
                f"partition of unity check failed: the allowed norm {allowed:.3e} is "
                f"not below {GalerkinCheck.MAX_ALLOWED_FRACTION * math.sqrt(count):.3e}"
                ", so it would not see a wrong boundary value"
            )
        if not measured <= allowed:
            raise RuntimeError(
                f"partition of unity check failed: the basis functions sum to 1 "
                f"within {measured:.3e} in the 2-norm, and the rounding of the local "
                f"solves allows {allowed:.3e}"
            )
        return self.Result(measured=measured, allowed=allowed)
