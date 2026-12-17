import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from numpy.typing import NDArray

from cell_problem import CellProblem
from knit_coefficient import KnitCoefficient


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class LaminateCheck:
    """
    The exactness check: the cell solver gives the exact matrix of a laminate.

    The coefficient ``a`` of a laminate depends on ``y_1`` only, with interfaces at
    multiples of ``1 / n_c``, where ``n_c`` is the number of squares along a side of
    the cell. Let ``φ`` be the share of the cell where ``a`` is high. Then
    ``A*_11 = (φ / high + (1 - φ) / low)^(-1)``, the harmonic mean, ``A*_22 = φ high
    + (1 - φ) low``, the arithmetic mean, and ``A*_12 = 0``, since the corrector
    ``χ_1`` has the derivative ``A*_11 / a - 1`` in ``y_1`` and ``χ_2 = 0``. That
    corrector is continuous and piecewise linear in ``y_1`` with its kinks on mesh
    lines, so it lies in the P1 space, and the discrete solution is the exact one up
    to rounding. The solver is the one of the picture, run on this coefficient, so
    the check also sees a wrong wiring of the periodic constraints.

    ``low`` and ``high`` are held here, outside the coefficient function, and so is
    the share ``φ``, which is computed here from the number of stitches: a coefficient
    whose values are scaled changes the solver's matrix and not these expected values.

    The check can fail on a wrong solver and cannot fail on a right one over every
    mesh and contrast that ``Parameters`` accepts. The allowed error of an entry is
    ``c ε n`` times its size, with ``n`` the number of triangles. So the diagonal
    allowed error relative to its entry is ``c ε n``, which is below ``1e-4`` for any
    ``n`` up to about ``5e10``, while ``Parameters`` caps ``n`` at 2 · 300^2; and the
    check sees a coefficient scaled by 1.001, which moves ``A*_ii`` by 1e-3 of itself.
    """

    MIN_STITCHES: ClassVar[int] = 2
    """The fewest stitches along a side that give a laminate of two kinds of stitch."""

    low: float
    """The value of the coefficient on a low stitch."""

    high: float
    """The value of the coefficient on a high stitch."""

    stitches: int
    """The number of stitches along a side of the cell, at least ``MIN_STITCHES``."""

    cells_per_stitch: int
    """The side of a stitch in squares of the mesh of the cell."""

    @dataclass(frozen=True, slots=True, kw_only=True)
    class Result:
        """The outcome of the laminate check."""

        matrix: NDArray[np.float64]
        """The matrix ``A*`` of the solver, shape ``(2, 2)``."""

        expected: NDArray[np.float64]
        """The exact matrix of the laminate, shape ``(2, 2)``."""

        error: float
        """The largest ``|A*_ij - expected_ij|``."""

        allowed: float
        """The largest error of an entry that the rounding explains."""

    def __post_init__(self) -> None:
        """
        Refuse values that do not define a laminate with two kinds of stitch.

        :raises ValueError: If ``low`` and ``high`` are not finite with
            ``0 < low < high``, if ``stitches`` is below 2, or if ``cells_per_stitch``
            is below 1.
        """
        if not (math.isfinite(self.high) and 0.0 < self.low < self.high):
            raise ValueError(
                f"need finite 0 < low < high, got low={self.low}, high={self.high}"
            )
        if self.stitches < self.MIN_STITCHES or self.cells_per_stitch < 1:
            raise ValueError(
                f"need at least {self.MIN_STITCHES} stitches of at least 1 cell, got "
                f"{self.stitches} and {self.cells_per_stitch}"
            )

    def verify(self) -> Result:
        """
        Solve the cell problems of the laminate and compare ``A*`` with its exact value.

        The allowed error of an entry is ``CellProblem.Solution.rounding`` of the size
        of the expected entry, ``A*_ii`` or ``√(A*_11 A*_22)`` for the off-diagonal
        one. It is taken from the expected values and not from the computed ones, so
        that a solver whose matrix is off by a factor does not enlarge its own bound.

        :returns: The solver's matrix, the exact matrix, and the error and bound.
        :raises RuntimeError: If an entry differs from its exact value by more than
            the allowed error.
        """
        coefficient = KnitCoefficient.laminate(
            stitches=self.stitches,
            low=self.low,
            high=self.high,
            cells_per_stitch=self.cells_per_stitch,
        )
        # Even columns are high, as ``KnitCoefficient.laminate`` defines them.
        share = math.ceil(self.stitches / 2) / self.stitches
        expected = np.array(
            [
                [1.0 / (share / self.high + (1.0 - share) / self.low), 0.0],
                [0.0, share * self.high + (1.0 - share) * self.low],
            ]
        )
        solution = CellProblem(coefficient=coefficient).solve()

        sizes = np.sqrt(np.outer(np.diag(expected), np.diag(expected)))
        allowed = np.array(
            [[solution.rounding(size=float(size)) for size in row] for row in sizes]
        )
        errors = np.abs(solution.matrix - expected)

        # Written as a negation, so that a NaN entry fails the check.
        if not np.all(errors <= allowed):
            raise RuntimeError(
                "laminate check failed: the matrix of the solver is "
                f"{solution.matrix.tolist()}, the exact matrix is "
                f"{expected.tolist()}, and the entries may differ by "
                f"{allowed.tolist()}"
            )
        return self.Result(
            matrix=solution.matrix,
            expected=expected,
            error=float(np.max(errors)),
            allowed=float(np.max(allowed)),
        )
