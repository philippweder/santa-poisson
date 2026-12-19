import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import scipy.sparse
import scipy.sparse.linalg
from numpy.typing import NDArray

from lod_solver import LodSolver
from q1_grid import Q1Grid


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class PetrovGalerkinCheck:
    """
    The scale check: the coarse solution satisfies the Petrov-Galerkin equations.

    With ``Λ`` the matrix of the coarse hats and ``Φ̃`` that of the corrected basis,
    as fine nodal vectors, the coarse system of the LOD is ``K' U = F'`` for the
    interior nodes, where ``K' = Λᵀ A Φ̃`` and ``F' = Λᵀ M f``, ``A`` and ``M`` being the
    fine stiffness and mass matrices. This is an identity of the method: gridlod
    sums, over the coarse cells ``T`` and over the four hats ``λ_j`` of ``T``, the
    entries ``a_T(λ_j, λ_i) - a_patch(Q_T λ_j, λ_i)`` into ``K``, where ``a_T`` is the
    form on ``T`` alone and ``Q_T λ_j`` lives on the patch of ``T`` and is 0 outside
    it. The sum of the cell hats ``λ_j`` over the cells ``T`` that share a node is
    the global hat, and ``a(Σ_T Q_T λ_j, λ_i)`` is the sum of the patch forms, since
    ``Q_T λ_j`` vanishes outside its patch. So ``K_ij = a(λ_j - Q λ_j, λ_i)`` with
    ``Q = Σ_T Q_T``, which is ``(Λᵀ A Φ̃)_ij``. The load is ``F = Λᵀ M f`` for the same
    reason: ``∫ f λ_i`` for the Q1 function ``f``.

    The check assembles ``A``, ``M`` and ``Λ`` with ``Q1Grid``, which gridlod does
    not use, and takes only ``Φ̃`` and ``U`` from the solution. It measures the
    residual ``‖K' U - F'‖`` of the free rows relative to ``‖F'‖``. A load or a
    stiffness matrix that the solver scaled by 1.001 shifts it by 1e-3, which the
    exactness check cannot see, and a basis that does not match the matrix ``K`` the
    solver used shifts it too. A sign error of the correctors it does not see: ``K'``
    and ``K`` change together. The exactness check of the correctors is for that.

    The check can fail on a wrong solver and cannot fail on a right one over every
    parameter ``Parameters`` accepts. The relative residual of a solver whose load or
    matrix is off by a factor ``1 + s`` is ``s``, and ``verify`` refuses an allowed
    value that is not below ``ceiling``, a tenth of the 1e-3 scale error that the day
    must see. That the allowed value of a right solver stays below ``ceiling``, and its
    residual below the allowed value, was run for the corners of the range of
    ``Parameters``: the contrast 10 and 1000, ``k`` from 1 to 4 and the extreme grids.
    Every other combination was not run.
    """

    MIN_COARSE_CELLS: ClassVar[int] = 2
    """The fewest coarse cells along a side: the system needs an interior node."""

    ASSEMBLY_FACTOR: ClassVar[float] = 10.0
    """
    The factor ``c`` in the allowed residual; a heuristic.

    It stands for the rounded terms in an entry of a sparse product and for the
    growth factor of the sparse LU of the coarse system, which is not bounded here.
    """

    coarse_cells: int
    """The number of coarse cells along a side of the square, ``N_H``."""

    fine_per_coarse: int
    """The number of fine cells along a side of a coarse cell, ``n_f``."""

    coefficient: NDArray[np.float64]
    """The value of ``a`` on each fine cell, the first axis fastest."""

    source: NDArray[np.float64]
    """The nodal values of ``f`` on the fine grid, the first axis fastest."""

    ceiling: float
    """The largest allowed relative residual that the check accepts."""

    def __post_init__(self) -> None:
        """
        Refuse a grid without interior nodes, arrays of the wrong size, a bad ceiling.

        :raises ValueError: If ``coarse_cells`` is below ``MIN_COARSE_CELLS``,
            ``fine_per_coarse`` is below 1, ``coefficient`` or ``source`` does not have
            one value per fine cell or node, or ``ceiling`` is not positive and finite.
        """
        if self.coarse_cells < self.MIN_COARSE_CELLS or self.fine_per_coarse < 1:
            raise ValueError(
                f"need coarse_cells >= {self.MIN_COARSE_CELLS} and fine_per_coarse "
                f">= 1, got {self.coarse_cells} and {self.fine_per_coarse}"
            )
        cells = self.coarse_cells * self.fine_per_coarse
        if self.coefficient.shape != (cells * cells,):
            raise ValueError(
                f"coefficient needs {cells * cells} values, got "
                f"{self.coefficient.shape}"
            )
        if self.source.shape != ((cells + 1) ** 2,):
            raise ValueError(
                f"source needs {(cells + 1) ** 2} values, got {self.source.shape}"
            )
        if not 0.0 < self.ceiling < math.inf:
            raise ValueError(f"ceiling must be positive and finite, got {self.ceiling}")

    @dataclass(frozen=True, slots=True, kw_only=True)
    class Result:
        """The outcome of the Petrov-Galerkin check."""

        residual: float
        """The relative residual ``‖K' U - F'‖ / ‖F'‖`` over the interior nodes."""

        allowed: float
        """The largest relative residual that the rounding of the solve explains."""

    def verify(self, solution: LodSolver.Solution) -> Result:
        """
        Assemble ``K'`` and ``F'`` afresh and measure the residual of ``U``.

        Let ``‖X‖`` be the bound ``√(‖X‖₁ ‖X‖∞)`` of the 2-norm of a matrix and the
        Euclidean norm of a vector. The matrix ``K'`` is rounded as the product of
        three sparse matrices, with an entry error of at most ``c ε |Λᵀ||A||Φ̃|``
        entrywise, which in norm is at most ``c ε ‖Λ‖ ‖A‖ ‖Φ̃‖``, and ``F'`` with
        ``c ε ‖Λ‖ ‖M‖ ‖f‖``. The computed ``U`` solves the free system with a backward
        error ``c ε ‖K'‖``, so the residual is at most
        ``c ε (‖Λ‖ ‖A‖ ‖Φ̃‖ ‖U‖ + ‖K'‖ ‖U‖ + ‖Λ‖ ‖M‖ ‖f‖ + ‖F'‖)``, ``c`` being
        ``ASSEMBLY_FACTOR``, the last term for the rounding of ``F'`` as the right
        side. The allowed relative residual is that over ``‖F'‖``. It is a bound on a
        residual, so no condition number enters.

        :param solution: The solution of the picture.
        :returns: The relative residual and its allowed value.
        :raises RuntimeError: If the load is zero or not finite, the allowed residual
            is not below ``ceiling``, or the residual is above it.
        """
        cells = self.coarse_cells * self.fine_per_coarse
        grid = Q1Grid(cells_x=cells, cells_y=cells, spacing=1.0 / cells)
        stiffness = grid.stiffness(self.coefficient)
        mass = grid.mass()
        hats = grid.hats(coarse_x=self.coarse_cells, coarse_y=self.coarse_cells)
        basis = solution.basis.tocsr()

        matrix = (hats.T @ (stiffness @ basis)).toarray()
        load = hats.T @ (mass @ self.source)
        nodes = np.arange((self.coarse_cells + 1) ** 2).reshape(
            self.coarse_cells + 1, self.coarse_cells + 1
        )
        free = nodes[1:-1, 1:-1].ravel()
        coarse = solution.coarse_values

        load_size = float(np.linalg.norm(load[free]))
        # Written as a negation, so that a NaN load fails too.
        if not (math.isfinite(load_size) and load_size > 0.0):
            raise RuntimeError(
                f"Petrov-Galerkin check failed: the load has the size {load_size}, "
                "so there is nothing to compare"
            )
        residual = float(
            np.linalg.norm(matrix[np.ix_(free, free)] @ coarse[free] - load[free])
            / load_size
        )

        solution_size = float(np.linalg.norm(coarse))
        rounding = (
            self._norm(hats) * self._norm(stiffness) * self._norm(basis) * solution_size
            + self._norm(matrix) * solution_size
            + self._norm(hats) * self._norm(mass) * float(np.linalg.norm(self.source))
            + float(np.linalg.norm(load))
        )
        allowed = (
            self.ASSEMBLY_FACTOR
            * float(np.finfo(np.float64).eps)
            * rounding
            / load_size
        )
        # Written as a negation, so that a NaN bound fails too.
        if not allowed < self.ceiling:
            raise RuntimeError(
                f"Petrov-Galerkin check failed: the allowed residual {allowed:.3e} is "
                f"not below {self.ceiling:g}, so it would let a small scale error pass"
            )
        # Written as a negation, so that a NaN residual fails the check.
        if not residual <= allowed:
            raise RuntimeError(
                f"Petrov-Galerkin check failed: the relative residual of the coarse "
                f"system is {residual:.3e}, the allowed residual is {allowed:.3e}"
            )
        return self.Result(residual=residual, allowed=allowed)

    @staticmethod
    def _norm(matrix: scipy.sparse.spmatrix | NDArray[np.float64]) -> float:
        """
        Return ``√(‖X‖₁ ‖X‖∞)``, a bound of the 2-norm that needs no eigenvalues.

        :param matrix: A sparse or dense matrix.
        :returns: The bound.
        """
        if scipy.sparse.issparse(matrix):
            one = scipy.sparse.linalg.norm(matrix, 1)
            infinity = scipy.sparse.linalg.norm(matrix, np.inf)
        else:
            one = np.linalg.norm(matrix, 1)
            infinity = np.linalg.norm(matrix, np.inf)
        return float(math.sqrt(one * infinity))
