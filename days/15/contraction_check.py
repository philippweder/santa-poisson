from dataclasses import dataclass
from typing import ClassVar

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

from multigrid_solver import MultigridSolver

jax.config.update("jax_enable_x64", True)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ContractionCheck:
    """
    The contraction check: every V-cycle shrinks the residual by a fixed factor.

    The check runs ``CYCLES`` V-cycles on the problem of the video, ``A_h u = 0`` from
    the snowflake error, and takes the ratios ``q_k = ||r_k|| / ||r_(k-1)||`` of the
    grid ``l2`` norms of the residual ``r_k = -A_h u_k`` of the fine grid after cycle
    ``k``. The first ratio is left out: it is unrepresentatively small, since the
    first cycle meets an error that the smoother removes at once. The largest of the
    others must stay below ``MAX_CONTRACTION``.

    A solver whose coarse-grid correction is wrong shrinks the residual slowly or not
    at all: the smoother alone reduces the rough part of the error and leaves the
    smooth part, whose ratio tends to 1. So the check sees a prolongation of the wrong
    size, a restriction or a coarse operator that does not match, and a smoother that
    does not smooth. It does not see a scale error of the operator that all levels
    share; ``SineModeCheck`` is for that. Nor does it see a fault that moves the ratio
    by less than the margin to the bound: running faulty solvers, a wrong direct solve
    on the one-point grid, a Jacobi smoother damped mildly, and a wrong scale on one
    coarse level at the fewest sweeps all passed.

    Range. The check can fail on a wrong solver and cannot fail on a right one for
    6 to 10 levels and 1 to 4 sweeps before and after the correction, each sweep count
    on its own. In that range the bound held for the right solver, and a prolongation
    multiplied by 0.5 gave ratios far above it, in every combination run. Only the six
    cycles run are judged: the ratios of a right solver still rise slowly after them
    towards the asymptotic factor, which stays below the bound too, with the least
    margin for one sweep on each side. A smoother with no sweep at all contracts too
    slowly for the bound and is refused with it. ``Parameters`` refuses values outside
    that range.

    Precision contract: ``float64``; the cycles of the check are those of the solver.
    """

    MAX_CONTRACTION: ClassVar[float] = 0.15
    """
    The largest ratio of successive residual norms that the check allows.

    A heuristic, with a wide margin over what red-black Gauss-Seidel with full
    weighting and bilinear prolongation reaches in V-cycles with two sweeps a side.
    """

    CYCLES: ClassVar[int] = 6
    """The number of V-cycles run; the ratios of cycles 2 to ``CYCLES`` are judged."""

    SKIPPED: ClassVar[int] = 1
    """The number of leading ratios left out, the one of the first cycle."""

    solver: MultigridSolver
    """The solver of the video."""

    initial: NDArray[np.float64]
    """The error of the video on the finest grid, the starting iterate."""

    @dataclass(frozen=True, slots=True, kw_only=True)
    class Result:
        """The outcome of the contraction check."""

        worst: float
        """The largest ratio over cycles 2 to ``CYCLES``."""

        allowed: float
        """The bound ``MAX_CONTRACTION``."""

        def __post_init__(self) -> None:
            """
            Refuse an allowed bound that is not positive.

            :raises ValueError: If ``allowed`` is not positive; a NaN is refused too.
            """
            if not self.allowed > 0.0:
                raise ValueError(f"allowed must be positive, got {self.allowed}")

    def __post_init__(self) -> None:
        """
        Refuse a starting error that is not the grid of the finest level.

        :raises ValueError: If ``initial`` does not have the shape of the finest grid.
        """
        side = self.solver.finest.size
        if self.initial.shape != (side, side):
            raise ValueError(
                f"initial must have shape {(side, side)}, got {self.initial.shape}"
            )

    def verify(self) -> Result:
        """
        Run the cycles and compare the largest ratio with the bound.

        :returns: The largest ratio and the bound.
        :raises RuntimeError: If the largest ratio is not below ``MAX_CONTRACTION``;
            a NaN ratio fails too.
        """
        rhs = self.solver.finest.zero_values
        iterate = jnp.asarray(self.initial)
        norms = [self.solver.residual_norm(iterate, rhs)]
        for _ in range(self.CYCLES):
            iterate = self.solver.cycle(iterate, rhs)
            norms.append(self.solver.residual_norm(iterate, rhs))

        ratios = np.asarray(norms[1:]) / np.asarray(norms[:-1])
        worst = float(np.max(ratios[self.SKIPPED :]))
        # Written as a negation, so that a NaN ratio fails the check.
        if not worst < self.MAX_CONTRACTION:
            raise RuntimeError(
                "contraction check failed: the residual shrank by the factor "
                f"{worst:.3f} in one V-cycle, the allowed factor is "
                f"{self.MAX_CONTRACTION}"
            )
        return self.Result(worst=worst, allowed=self.MAX_CONTRACTION)
