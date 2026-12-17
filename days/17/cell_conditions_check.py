from dataclasses import dataclass
from typing import ClassVar

import dolfinx.fem
import numpy as np
import ufl
from numpy.typing import NDArray

from cell_problem import CellProblem


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class CellConditionsCheck:
    """
    The checks of the conditions that the cell solver imposes, and the picture uses.

    Four checks run on a ``CellProblem.Solution`` in this order, and each raises
    ``RuntimeError`` naming the measured and the allowed value.

    Periodicity: the corrector ``χ_j`` takes the same value at the two nodes of every
    pair on opposite edges, the right and left edges and the top and bottom edges,
    the four corners included. This sees a constraint that was left out, a corner
    among them, and nothing else: a wrong matrix from a periodic corrector passes, as
    a fixed corner ``(0, 0)`` gives, and the exactness check of the laminate sees that.

    Zero mean: ``∫_Y χ_j = 0``. This sees a forgotten mean subtraction, and only that:
    the matrix ``A*`` depends on the gradients of ``χ_j``, which a constant does not
    change, so no other check sees it either.

    Symmetry: ``A*_12 = A*_21``. Both entries are the same sum of the same products,
    so a solver that assembles them by one formula passes by construction, and the
    check sees an entry that was assembled otherwise.

    Bounds: both eigenvalues of ``A*`` lie between the harmonic mean ``(∫ 1/a)^(-1)``
    and the arithmetic mean ``∫ a`` of the coefficient over ``Y``, the Reuss and Voigt
    bounds. For the Galerkin matrix they hold exactly. For a unit vector ``ξ``,
    ``ξᵀA*ξ`` is the minimum of ``∫ a |ξ + ∇χ|^2`` over periodic P1 functions ``χ``,
    so it is at most the value ``∫ a`` at ``χ = 0`` (Voigt). And ``∫ ξ·(ξ + ∇χ) = 1``,
    since a periodic function has ``∫ ∇χ = 0``, so by the Cauchy-Schwarz inequality
    ``1 ≤ (∫ 1/a)(∫ a |ξ + ∇χ|^2)`` (Reuss). The check sees a matrix outside the
    bounds, as a missing edge constraint gives, which frees the corrector and lowers its
    energy; it does not see an error that stays inside them, as a missing corner
    constraint gives.

    The mean and the bounds are measured on the coefficient that the solver used. The
    mean check can fail only where the mean that was subtracted is above its allowed
    value; ``verify`` refuses to run otherwise, since it would pass a forgotten
    subtraction.

    Range of ``Parameters``: the allowed value of every check is
    ``CellProblem.ROUNDING_FACTOR ε n`` times the size it guards, ``n`` the number of
    triangles of the cell, at most twice the square of ``Parameters.MAX_FINE_CELLS``, so
    it is below ``1e-9`` of that size whatever the contrast. A left-out constraint
    moves paired values, and a forgotten subtraction the mean, by the size of the
    corrector, and a matrix outside the bounds is outside by far more than the allowed
    value, so each can fail on a wrong solver. A right solver cannot fail them: its
    constraints are exact up to rounding, and the bounds hold exactly for the Galerkin
    matrix. The symmetry check cannot fail on this assembly, as said above; it is kept
    as the Specification lists it. The zero-mean check also needs a subtracted mean
    above its allowed value, and ``verify`` says "cannot run" where that is lost. That
    happens for a cell of 2 stitches of 2 squares each, which ``Parameters`` refuses,
    and was not met for any value that ``Parameters`` accepts in the runs of this day.
    """

    RESOLUTION_MARGIN: ClassVar[float] = 10.0
    """
    The factor between the shift of the mean and its allowed value.

    A heuristic: a decade, so that the mean check sees a forgotten subtraction by
    more than luck.
    """

    @dataclass(frozen=True, slots=True, kw_only=True)
    class Result:
        """What the checks measured, and what they allowed."""

        pairing: float
        """The largest ``|χ_j(x) - χ_j(x')|`` over the pairs and the two correctors."""

        mean: float
        """The largest ``|∫ χ_j|`` over the two correctors."""

        asymmetry: float
        """The value ``|A*_12 - A*_21|``."""

        reuss_excess: float
        """The distance of the smallest eigenvalue below the harmonic mean, or less."""

        voigt_excess: float
        """The distance of the largest eigenvalue above the arithmetic mean, or less."""

        allowed: float
        """The largest difference of values or mean that rounding explains."""

    def verify(self, solution: CellProblem.Solution) -> Result:
        """
        Run the four checks on ``solution``.

        The allowed value of every check is ``Solution.rounding``: for a pair of
        values and a mean it is taken with the size ``‖χ_j‖∞``, which bounds the sum
        of the absolute terms of ``∫ χ_j``, and for the symmetry with the size
        ``√(A*_11 A*_22)`` of the off-diagonal entry. The bounds are compared with the
        size of the arithmetic mean, which bounds every entry of ``A*``. The values of
        a pair agree to a few units of rounding when the constraint is imposed, and the
        allowed value is the looser bound of a sum, a heuristic for this difference.

        :param solution: The correctors, the coefficient and the matrix of the cell.
        :returns: What was measured and what was allowed.
        :raises RuntimeError: If a check fails, or the mean subtracted from a
            corrector is not above its allowed value by the margin.
        """
        space = solution.correctors[0].function_space
        nodes = space.tabulate_dof_coordinates()[:, :2]
        peaks = [float(np.max(np.abs(chi.x.array))) for chi in solution.correctors]
        allowed = max(solution.rounding(size=peak) for peak in peaks)

        pairing = max(
            self._pair_error(nodes, chi.x.array, axis)
            for chi in solution.correctors
            for axis in (0, 1)
        )
        # Written as a negation, so that a NaN difference fails the check.
        if not pairing <= allowed:
            raise RuntimeError(
                "periodicity check failed: a corrector differs by "
                f"{pairing:.3e} between paired nodes, the allowed difference is "
                f"{allowed:.3e}"
            )

        means = [
            float(dolfinx.fem.assemble_scalar(dolfinx.fem.form(chi * ufl.dx)))
            for chi in solution.correctors
        ]
        mean = max(abs(value) for value in means)
        # A forgotten subtraction must leave a mean above the allowed one.
        smallest_shift = min(abs(shift) for shift in solution.shifts)
        shift_needed = self.RESOLUTION_MARGIN * allowed
        if not smallest_shift > shift_needed:
            raise RuntimeError(
                f"zero mean check cannot run: the smallest mean {smallest_shift:.3e} "
                f"that was subtracted is not above {shift_needed:.3e}, so a "
                "forgotten subtraction would pass"
            )
        if not mean <= allowed:
            raise RuntimeError(
                f"zero mean check failed: the mean of a corrector is {mean:.3e}, "
                f"the allowed mean is {allowed:.3e}"
            )

        matrix = solution.matrix
        asymmetry = float(abs(matrix[0, 1] - matrix[1, 0]))
        allowed_symmetry = solution.rounding(
            size=float(np.sqrt(abs(matrix[0, 0] * matrix[1, 1])))
        )
        if not asymmetry <= allowed_symmetry:
            raise RuntimeError(
                f"symmetry check failed: A* has |A*_12 - A*_21| = {asymmetry:.3e}, "
                f"the allowed difference is {allowed_symmetry:.3e}"
            )

        coefficient = solution.coefficient
        arithmetic = float(
            dolfinx.fem.assemble_scalar(dolfinx.fem.form(coefficient * ufl.dx))
        )
        harmonic = 1.0 / float(
            dolfinx.fem.assemble_scalar(dolfinx.fem.form(1.0 / coefficient * ufl.dx))
        )
        slack = solution.rounding(size=arithmetic)
        eigenvalues = np.linalg.eigvalsh(0.5 * (matrix + matrix.T))
        reuss_excess = float(harmonic - eigenvalues[0])
        voigt_excess = float(eigenvalues[-1] - arithmetic)
        if not reuss_excess <= slack:
            raise RuntimeError(
                f"bounds check failed: the smallest eigenvalue {eigenvalues[0]:.9e} "
                f"is below the harmonic mean {harmonic:.9e} by more than {slack:.3e}"
            )
        if not voigt_excess <= slack:
            raise RuntimeError(
                f"bounds check failed: the largest eigenvalue {eigenvalues[-1]:.9e} "
                f"is above the arithmetic mean {arithmetic:.9e} by more than "
                f"{slack:.3e}"
            )
        return self.Result(
            pairing=pairing,
            mean=mean,
            asymmetry=asymmetry,
            reuss_excess=reuss_excess,
            voigt_excess=voigt_excess,
            allowed=allowed,
        )

    @staticmethod
    def _pair_error(
        nodes: NDArray[np.float64], values: NDArray[np.float64], axis: int
    ) -> float:
        """
        Return the largest difference of ``values`` between two opposite edges.

        The edge at coordinate 1 along ``axis`` is paired with the edge at 0, node by
        node in the order of the other coordinate, from the coordinates of ``nodes``.
        The mesh of the cell is a structured unit square, whose opposite edges hold the
        same count of points.

        :param nodes: The coordinates of the nodes, shape ``(n, 2)``.
        :param values: The nodal values, shape ``(n,)``.
        :param axis: The axis that is perpendicular to the edges.
        :returns: The largest ``|value(x) - value(x')|`` over the pairs ``x, x'``.
        """
        other = 1 - axis
        far = np.flatnonzero(np.isclose(nodes[:, axis], 1.0))
        near = np.flatnonzero(np.isclose(nodes[:, axis], 0.0))
        far = far[np.argsort(nodes[far, other])]
        near = near[np.argsort(nodes[near, other])]
        return float(np.max(np.abs(values[far] - values[near])))
