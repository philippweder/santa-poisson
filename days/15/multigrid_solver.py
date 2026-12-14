from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass
from typing import ClassVar

import jax

from grid_level import GridLevel
from v_cycle_stage import VCycleStage

jax.config.update("jax_enable_x64", True)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class MultigridSolver:
    """
    Geometric multigrid V-cycles for ``A_h u = f``, with red-black Gauss-Seidel.

    The hierarchy is the grids of ``GridLevel`` from ``levels`` down to level 1. A
    cycle smooths ``pre_smoothing`` times with red-black Gauss-Seidel, restricts the
    residual by full weighting, solves the correction equation on the next coarser
    grid by the same cycle, with the zero initial guess, prolongs the correction
    bilinearly and adds it, and smooths ``post_smoothing`` times. Level 1, one point,
    is solved directly. The operator is rediscretised on every level.

    ``stages`` is the one implementation of the cycle and yields what each step has
    done, for the video; ``cycle`` and ``solve`` run it and keep the result, so the
    picture and the solver cannot differ.
    """

    MIN_LEVELS: ClassVar[int] = 2
    """The fewest grids: the finest and the coarsest are different levels."""

    levels: int
    """The number of grids; the finest has ``2**levels - 1`` points a side."""

    pre_smoothing: int
    """The number of red-black sweeps before the coarse-grid correction."""

    post_smoothing: int
    """The number of red-black sweeps after it."""

    max_cycles: int
    """The cap on the cycles of ``solve``."""

    @dataclass(frozen=True, slots=True, kw_only=True, eq=False)
    class Solution:
        """The outcome of ``solve``."""

        iterate: jax.Array
        """The approximate solution on the finest grid."""

        cycles: int
        """The number of V-cycles run."""

        residual_norm: float
        """The grid ``l2`` norm of the residual of the iterate."""

        def __post_init__(self) -> None:
            """
            Refuse a negative number of cycles.

            :raises ValueError: If ``cycles`` is negative.
            """
            if self.cycles < 0:
                raise ValueError(f"cycles must not be negative, got {self.cycles}")

    def __post_init__(self) -> None:
        """
        Refuse fewer than two levels, negative sweep counts and a cap below 1.

        :raises ValueError: If ``levels`` is below 2, a smoothing count is negative,
            or ``max_cycles`` is below 1.
        """
        if self.levels < self.MIN_LEVELS:
            raise ValueError(
                f"levels must be at least {self.MIN_LEVELS}, got {self.levels}"
            )
        if self.pre_smoothing < 0 or self.post_smoothing < 0:
            raise ValueError(
                "the smoothing counts must not be negative, got "
                f"{self.pre_smoothing} and {self.post_smoothing}"
            )
        if self.max_cycles < 1:
            raise ValueError(f"max_cycles must be at least 1, got {self.max_cycles}")

    @staticmethod
    def stages_per_cycle(levels: int) -> int:
        """
        Return the number of stages of one cycle on ``levels`` grids.

        The cycle yields one stage after the pre-smoothing on each level but the
        coarsest, one for the direct solve and one after the post-smoothing on each
        level but the coarsest: ``2 levels - 1``.

        :param levels: The number of grids.
        :returns: The number of stages.
        """
        return 2 * levels - 1

    @property
    def finest(self) -> GridLevel:
        """The finest grid."""
        return GridLevel(level=self.levels)

    def stages(self, iterate: jax.Array, rhs: jax.Array) -> Iterator[VCycleStage]:
        """
        Run one V-cycle and yield a stage after each step.

        The last stage holds the new approximation.

        :param iterate: The iterate on the finest grid, shape ``(n, n)``.
        :param rhs: The right-hand side on the finest grid, shape ``(n, n)``.
        :returns: The stages in order, ``stages_per_cycle(levels)`` of them.
        """
        return self._descend(self.levels, iterate=iterate, rhs=rhs, fine=iterate)

    def cycle(self, iterate: jax.Array, rhs: jax.Array) -> jax.Array:
        """
        Run one V-cycle and return the new approximation.

        :param iterate: The iterate on the finest grid, shape ``(n, n)``.
        :param rhs: The right-hand side on the finest grid, shape ``(n, n)``.
        :returns: The new approximation on the finest grid.
        """
        # The last stage of a cycle holds its new approximation.
        return deque(self.stages(iterate, rhs), maxlen=1)[0].iterate

    def residual_norm(self, iterate: jax.Array, rhs: jax.Array) -> float:
        """
        Return the grid ``l2`` norm of the residual on the finest grid.

        The residual is ``rhs - A_h`` of the ``iterate``.

        :param iterate: The iterate, shape ``(n, n)``.
        :param rhs: The right-hand side, shape ``(n, n)``.
        :returns: The norm.
        """
        return self.finest.norm(self.finest.residual(iterate, rhs))

    def record(
        self, iterate: jax.Array, rhs: jax.Array, *, cycles: int
    ) -> list[VCycleStage]:
        """
        Run the V-cycle repeatedly and keep every stage, after a stage of the start.

        :param iterate: The starting iterate on the finest grid.
        :param rhs: The right-hand side on the finest grid.
        :param cycles: The number of cycles to run, at least 1.
        :returns: The start stage, then the stages of each cycle in order.
        :raises ValueError: If ``cycles`` is below 1.
        """
        if cycles < 1:
            raise ValueError(f"cycles must be at least 1, got {cycles}")
        stages = [
            VCycleStage(
                kind=VCycleStage.Kind.START,
                level=self.levels,
                values=self.finest.residual(iterate, rhs),
                iterate=iterate,
            )
        ]
        for _ in range(cycles):
            stages.extend(self.stages(stages[-1].iterate, rhs))
        return stages

    def solve(self, iterate: jax.Array, rhs: jax.Array, *, rtol: float) -> Solution:
        """
        Run V-cycles until the residual norm is at most ``rtol`` times that of ``rhs``.

        The norm is the grid ``l2`` norm of the finest grid and the residual is
        ``rhs - A_h`` of the ``iterate``, computed afresh before each cycle.

        :param iterate: The initial guess, shape ``(n, n)``.
        :param rhs: The right-hand side on the finest grid, shape ``(n, n)``.
        :param rtol: The relative tolerance on the residual, positive.
        :returns: The solution, the number of cycles and its residual norm.
        :raises RuntimeError: If ``max_cycles`` cycles do not reach the tolerance,
            or the residual is NaN.
        """
        target = rtol * self.finest.norm(rhs)
        norm = self.residual_norm(iterate, rhs)
        cycles = 0
        # Written as a negation, so that a NaN residual runs to the cap and fails.
        while cycles < self.max_cycles and not norm <= target:
            iterate = self.cycle(iterate, rhs)
            norm = self.residual_norm(iterate, rhs)
            cycles += 1
        if not norm <= target:
            raise RuntimeError(
                f"the solve did not reach the tolerance in {self.max_cycles} "
                f"V-cycles: the residual norm is {norm:.3e}, the target is "
                f"{target:.3e}"
            )
        return self.Solution(iterate=iterate, cycles=cycles, residual_norm=norm)

    def _descend(
        self, level: int, *, iterate: jax.Array, rhs: jax.Array, fine: jax.Array
    ) -> Iterator[VCycleStage]:
        """
        Run the cycle on one grid and yield its stages, the correction coming last.

        The generator returns the new approximation of the grid, which a caller one
        grid up takes with ``yield from``.

        :param level: The grid to work on.
        :param iterate: The approximation on that grid.
        :param rhs: The right-hand side on that grid.
        :param fine: The approximation on the finest grid as it stands, shown by every
            stage while the cycle works on the coarser grids.
        :returns: The stages, and the new approximation as the value of the generator.
        """
        grid = GridLevel(level=level)
        if level == 1:
            iterate = grid.solve_exactly(rhs)
            yield VCycleStage(
                kind=VCycleStage.Kind.COARSE_SOLVED,
                level=level,
                values=iterate,
                iterate=fine,
            )
            return iterate

        iterate = grid.smooth(iterate, rhs, sweep_count=self.pre_smoothing)
        fine = iterate if level == self.levels else fine
        residual = grid.residual(iterate, rhs)
        yield VCycleStage(
            kind=VCycleStage.Kind.PRE_SMOOTHED,
            level=level,
            values=residual,
            iterate=fine,
        )

        coarse = GridLevel(level=level - 1)
        correction = yield from self._descend(
            level - 1,
            iterate=coarse.zero_values,
            rhs=grid.restrict(residual),
            fine=fine,
        )
        iterate = grid.smooth(
            iterate + grid.prolong(correction), rhs, sweep_count=self.post_smoothing
        )
        fine = iterate if level == self.levels else fine
        yield VCycleStage(
            kind=VCycleStage.Kind.POST_SMOOTHED,
            level=level,
            values=iterate,
            iterate=fine,
        )
        return iterate
