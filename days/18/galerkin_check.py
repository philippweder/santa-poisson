from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import scipy.sparse
import scipy.sparse.linalg

from dolfinx_system import DolfinxSystem
from lamp_source import LampSource
from msfem_solver import MsfemSolver
from multiscale_mesh import MultiscaleMesh


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class GalerkinCheck:
    """
    The scale check: the solution satisfies the Galerkin equations of the fine matrices.

    The solver sums the coarse system triangle by triangle from the local matrices.
    Here it is formed a second way, globally: ``K' = Φᵀ A Φ`` and ``F' = Φᵀ M f`` from
    the glued basis ``Φ``, the fine stiffness matrix ``A`` and the fine mass matrix
    ``M`` that ``DolfinxSystem`` assembles, and the source ``f`` that the check takes
    from ``LampSource`` itself. The two systems are the same sums in another order, so
    the solution ``U`` of the solver satisfies ``K' U = F'`` on the interior vertices
    up to rounding, and a load or an operator that is off by a factor does not: the
    residual is that factor times ``‖F'‖``. The check cannot see a basis that is wrong
    in the same way in both routes, which the other checks own.

    The check can fail on a scale error of ``SMALLEST_SCALE_ERROR`` and cannot fail on
    a right solve, over every mesh and contrast ``Parameters`` accepts: the allowed
    residual stays below ``MAX_ALLOWED_FRACTION`` of ``‖F'‖``, a decade below that
    error, and ``verify`` refuses to run when it does not. This was observed at the
    corners of the accepted range, not proved for all of it.
    """

    SMALLEST_SCALE_ERROR: ClassVar[float] = 1.0e-3
    """
    The relative scale error that the check must be able to see: 0.1 %.

    A policy choice: a load or an operator off by this factor must fail the check.
    """

    RESOLUTION_MARGIN: ClassVar[float] = 10.0
    """
    The factor between the allowed residual and the scale error that must be seen.

    A heuristic: a decade, so that a pass and a break are separated by more than luck.
    """

    MAX_ALLOWED_FRACTION: ClassVar[float] = SMALLEST_SCALE_ERROR / RESOLUTION_MARGIN
    """
    The largest allowed value of a check, as a fraction of what the check guards.

    The Specification of the day asks for ``1e-4``: the smallest scale error over the
    margin. The partition of unity check refuses a bound above it too.
    """

    @dataclass(frozen=True, slots=True, kw_only=True)
    class Result:
        """The outcome of the Galerkin check."""

        measured: float
        """The 2-norm of ``K' U - F'`` over the interior coarse vertices."""

        allowed: float
        """The largest norm that the rounding explains."""

        load: float
        """The 2-norm of ``F'`` over the interior coarse vertices."""

    def verify(
        self,
        *,
        system: DolfinxSystem,
        mesh: MultiscaleMesh,
        source: LampSource,
        result: MsfemSolver.Result,
    ) -> Result:
        """
        Compare ``K' U`` with ``F'`` on the interior coarse vertices.

        With ``R = K' Û - F'`` for the computed ``Û``, the coarse boundary vertices
        carry ``U = 0``, so only the interior block enters. Write
        ``R = (K' - K) Û - ΔK Û + (F - F')``, with ``K`` and ``F`` the solver's
        matrix and load and ``(K + ΔK) Û = F`` the backward error of its solve,
        ``‖ΔK‖₂ ≤ c ε ‖K‖₂``, ``c`` the ``MsfemSolver.BACKWARD_ERROR_FACTOR`` and
        ``ε`` the machine epsilon. The two routes form each entry of ``K`` and ``F``
        as the same sum of products, in another order and from matrices that agree
        up to a few ``ε``, so by the usual bound on a sum of products
        ``|K' - K| ≤ 2 c ε |Φ|ᵀ |A| |Φ|`` and ``|F - F'| ≤ 2 c ε |Φ|ᵀ M |f|`` entry
        by entry. ``M`` has no negative entry, and ``‖K‖₂ ≤ ‖K'‖₁`` to first order,
        for the symmetric matrix. Hence
        ``allowed = c ε (2 ‖|Φ|ᵀ |A| |Φ| |Û|‖₂ + 2 ‖|Φ|ᵀ M |f|‖₂ + ‖K'‖₁ ‖Û‖₂)``,
        on the interior rows. The factor ``c`` also covers the length of the sums, up
        to a few thousand terms, and stays a heuristic.

        The allowed value must be below ``MAX_ALLOWED_FRACTION`` of ``‖F'‖``: a bound
        looser than that would let the scale error that the check exists for pass.

        :param system: The fine matrices, assembled by DOLFINx.
        :param mesh: The meshes of the unit square.
        :param source: The source ``f``, taken at the fine nodes by the check.
        :param result: The outcome of the solver; its load and stiffness are not read.
        :returns: The residual, the allowed value and the load norm.
        :raises RuntimeError: If the residual is above the allowed value or is NaN, or
            if the allowed value is not below ``MAX_ALLOWED_FRACTION`` of ``‖F'‖``.
        """
        free = ~mesh.coarse_boundary_nodes
        basis = result.basis
        absolute = abs(basis)
        values = source.values(mesh.coordinates)

        stiffness = (basis.T @ system.stiffness @ basis).tocsr()[free][:, free]
        load = (basis.T @ (system.mass @ values))[free]
        unknowns = result.coefficients[free]

        measured = float(np.linalg.norm(stiffness @ unknowns - load))
        size = float(np.linalg.norm(load))
        sums = (
            absolute.T @ (abs(system.stiffness) @ (absolute @ abs(result.coefficients)))
        )[free]
        loads = (absolute.T @ (system.mass @ abs(values)))[free]
        allowed = (
            MsfemSolver.BACKWARD_ERROR_FACTOR
            * MsfemSolver.EPSILON
            * (
                2.0 * float(np.linalg.norm(sums))
                + 2.0 * float(np.linalg.norm(loads))
                + float(scipy.sparse.linalg.norm(stiffness, 1))
                * float(np.linalg.norm(unknowns))
            )
        )

        # Written as a negation, so that a NaN bound fails too.
        if not allowed < self.MAX_ALLOWED_FRACTION * size:
            raise RuntimeError(
                f"Galerkin check failed: the allowed residual {allowed:.3e} is not "
                f"below {self.MAX_ALLOWED_FRACTION * size:.3e}, so it would let a "
                "small scale error pass"
            )
        if not measured <= allowed:
            raise RuntimeError(
                f"Galerkin check failed: the residual of K'U = F' is {measured:.3e} "
                f"against a load of norm {size:.3e}, and the rounding allows "
                f"{allowed:.3e}"
            )
        return self.Result(measured=measured, allowed=allowed, load=size)
