import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from numpy.typing import NDArray

from lod_solver import LodSolver


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ConditionsCheck:
    """
    The checks of the imposed conditions: boundary values and partition of unity.

    The LOD solution ``u = Σ_j U_j φ̃_j`` satisfies ``u = 0`` on the boundary of the
    square: ``U_j = 0`` at the boundary nodes, and every corrected basis function of an
    interior node vanishes on the boundary, since its hat does and its corrector
    vanishes on the boundary of the patch, which includes that of the square. The check
    measures ``max |u|`` over the fine boundary nodes. A condition that was left out,
    or set to another value, leaves boundary values far above the allowed value.

    The corrected basis also sums to 1, ``Σ_j φ̃_j = 1``: the hats do, and the
    corrector of a constant is 0, since ``a_patch(Q, w) = a_T(1, w) = 0`` for every
    ``w`` makes ``Q = 0``. The check measures ``max |Σ_j φ̃_j - 1|`` over all fine
    nodes. It sees correctors that do not add up to 0, and basis functions altered by a
    constant; it does not see a corrector that has the wrong sign, which also sums to
    0.

    The checks can fail on a wrong solver and cannot fail on a right one over every
    parameter ``Parameters`` accepts. The allowed value of the boundary check is a
    rounding of the size of the solution, whatever the grid and the contrast. That of
    the partition of unity is ``partition_allowed``, below, which grows with the
    contrast, the number of layers and the square of the number of fine cells along a
    side; ``verify`` refuses one that is not below ``ceiling``. At the largest values
    that ``Parameters`` accepts of the three it is about 2e-5, below the ceiling 1e-4.
    That the measured deviation of a right solver stays below it was run for the
    corners of the range, not for every other combination.
    """

    BOUNDARY_FACTOR: ClassVar[float] = 1.0
    """
    The factor ``c`` on ``ε ‖u‖∞`` that is allowed at a boundary node; a heuristic.

    The corrector solves write exact zeros at the fixed nodes of a patch, so a nonzero
    value is a defect; the factor allows rounding in a solver's way of imposing it.
    """

    SMALLEST_EIGENVALUE_FACTOR: ClassVar[float] = 2.0 * math.pi**2 / 9.0
    """
    The factor ``2π² / 9`` in the lower bound ``2π² a_min h² / 9`` of an eigenvalue.

    ``condition_bound`` derives it: ``2π²`` is the smallest Dirichlet eigenvalue of
    the unit square, and ``h²/9`` that of the Q1 mass matrix.
    """

    STIFFNESS_ROW_SUM: ClassVar[float] = 16.0 / 3.0
    """
    The factor ``16/3`` in the upper bound ``16/3 a_max`` of the largest eigenvalue.

    A local Q1 stiffness matrix has the absolute row sum ``4/3`` and a node lies in at
    most 4 cells, so ``‖A‖₂ ≤ ‖A‖₁ ≤ 16/3 a_max``.
    """

    coarse_cells: int
    """The number of coarse cells along a side of the square, ``N_H``."""

    fine_per_coarse: int
    """The number of fine cells along a side of a coarse cell, ``n_f``."""

    layers: int
    """The number of layers of coarse cells in a patch, ``k``."""

    coefficient: NDArray[np.float64]
    """The value of ``a`` on each fine cell, the first axis fastest."""

    ceiling: float
    """The largest allowed value that the checks accept."""

    def __post_init__(self) -> None:
        """
        Refuse a grid without cells, a coefficient of the wrong size, a bad ceiling.

        :raises ValueError: If ``coarse_cells``, ``fine_per_coarse`` or ``layers`` is
            below 1, ``coefficient`` does not have one positive value per fine cell, or
            ``ceiling`` is not positive and finite.
        """
        if self.coarse_cells < 1 or self.fine_per_coarse < 1 or self.layers < 1:
            raise ValueError(
                "coarse_cells, fine_per_coarse and layers must be at least 1, got "
                f"{self.coarse_cells}, {self.fine_per_coarse} and {self.layers}"
            )
        cells = self.coarse_cells * self.fine_per_coarse
        if self.coefficient.shape != (cells * cells,) or not np.all(
            self.coefficient > 0.0
        ):
            raise ValueError(
                f"coefficient needs {cells * cells} positive values, got shape "
                f"{self.coefficient.shape}"
            )
        if not 0.0 < self.ceiling < math.inf:
            raise ValueError(f"ceiling must be positive and finite, got {self.ceiling}")

    @dataclass(frozen=True, slots=True, kw_only=True)
    class Result:
        """The outcome of the checks of the imposed conditions."""

        boundary: float
        """The largest ``|u|`` over the boundary nodes."""

        boundary_allowed: float
        """The largest boundary value that the check allows."""

        partition: float
        """The largest ``|Σ_j φ̃_j - 1|`` over the fine nodes."""

        partition_allowed: float
        """The largest deviation of the partition of unity that the check allows."""

    @property
    def condition_bound(self) -> float:
        """
        An upper bound of the condition number of a patch matrix on its free nodes.

        The matrix ``A`` of a patch, restricted to the Q1 functions ``v`` that vanish on
        the boundary of the patch, has the condition number ``λ_max / λ_min``. The
        largest eigenvalue is at most ``STIFFNESS_ROW_SUM a_max``. For the smallest,
        the patch lies in the unit square, so
        ``vᵀ A v ≥ a_min ∫|∇v|² ≥ a_min 2π² ∫ v²``, by the first Dirichlet eigenvalue
        ``2π²`` of the unit square, which no subset lowers. And
        ``∫ v² = vᵀ M v ≥ (h²/9) ‖v‖²``, since the smallest eigenvalue of the
        one-dimensional mass matrix ``h/6 · tridiag(1, 4, 1)`` is at least ``h/3`` and
        that of the two-dimensional one is its square. So
        ``λ_min ≥ SMALLEST_EIGENVALUE_FACTOR a_min h²``.

        :returns: ``STIFFNESS_ROW_SUM a_max / (SMALLEST_EIGENVALUE_FACTOR a_min h²)``.
        """
        spacing = 1.0 / (self.coarse_cells * self.fine_per_coarse)
        return (
            self.STIFFNESS_ROW_SUM
            * float(np.max(self.coefficient))
            / (
                self.SMALLEST_EIGENVALUE_FACTOR
                * float(np.min(self.coefficient))
                * spacing**2
            )
        )

    @property
    def partition_allowed(self) -> float:
        """
        The deviation of ``Σ_j φ̃_j`` from 1 that the rounding of the correctors allows.

        At a fine node the sum is ``1 - Σ Q̂_{T,i}`` over the cells ``T`` whose patch
        holds the node and their four hats, which is 0 in exact arithmetic. At most
        ``(2k + 2)²`` cells, within ``k`` layers of the at most four coarse cells at the
        node, hold it, so at most ``G = 4 (2k + 2)²`` correctors are summed. Each has
        relative error about ``ε κ`` for a backward stable solve, ``κ`` the
        ``condition_bound``, taking its size as 1. So ``allowed = G ε κ``.

        That the correctors have size 1 and the solves are backward stable with the
        constant 1 is a heuristic: gridlod's Schur complement route is not shown to meet
        it. The bound is far above what is measured; it must see a break and be refused
        if it ever grows to the size of one.

        :returns: The allowed deviation.
        """
        return (
            4.0
            * (2 * self.layers + 2) ** 2
            * float(np.finfo(np.float64).eps)
            * self.condition_bound
        )

    def verify(self, solution: LodSolver.Solution) -> Result:
        """
        Measure the boundary values and the partition of unity.

        The boundary allowed value is ``BOUNDARY_FACTOR ε ‖u‖∞``.

        :param solution: The solution of the picture.
        :returns: The measured deviations and the allowed ones.
        :raises RuntimeError: If a boundary value is above its allowed value, the
            allowed deviation of the partition of unity is not below ``ceiling``, or the
            partition of unity is off by more than that.
        """
        side = self.coarse_cells * self.fine_per_coarse + 1
        field = solution.values.reshape(side, side)
        boundary = np.concatenate([field[0], field[-1], field[:, 0], field[:, -1]])
        peak = float(np.max(np.abs(solution.values)))
        boundary_error = float(np.max(np.abs(boundary)))
        boundary_allowed = self.BOUNDARY_FACTOR * float(np.finfo(np.float64).eps) * peak
        # Written as a negation, so that a NaN boundary value fails the check.
        if not boundary_error <= boundary_allowed:
            raise RuntimeError(
                f"boundary check failed: the LOD solution is {boundary_error:.3e} at a "
                f"boundary node, the allowed value is {boundary_allowed:.3e}"
            )

        coarse_nodes = (self.coarse_cells + 1) ** 2
        partition_error = float(
            np.max(np.abs(solution.basis @ np.ones(coarse_nodes) - 1.0))
        )
        partition_allowed = self.partition_allowed
        # Written as a negation, so that a NaN bound fails too.
        if not partition_allowed < self.ceiling:
            raise RuntimeError(
                "partition check failed: the allowed deviation "
                f"{partition_allowed:.3e} is not below {self.ceiling:g}, so it would "
                "let a small error pass"
            )
        # Written as a negation, so that a NaN deviation fails the check.
        if not partition_error <= partition_allowed:
            raise RuntimeError(
                f"partition check failed: the corrected basis sums to 1 within "
                f"{partition_error:.3e}, the allowed deviation is "
                f"{partition_allowed:.3e}"
            )
        return self.Result(
            boundary=boundary_error,
            boundary_allowed=boundary_allowed,
            partition=partition_error,
            partition_allowed=partition_allowed,
        )
