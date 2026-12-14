import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from grid_level import GridLevel
from v_cycle_stage import VCycleStage


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class StageCheck:
    """
    The checks on the recorded stages of the video, before any frame is drawn.

    Rim. The grid holds the interior points only, and the Dirichlet values on the rim
    of the square are 0 and are not stored, so the iterate is zero there at every stage
    by construction. ``verify_rim`` embeds the finest iterate and the values of each
    stage in the array of the whole square, with ``GridLevel.embed``, the embedding
    that the figure draws, and requires the rim to be exactly zero. Since the rim is
    written by that embedding, the check fails only if the embedding writes another
    value or the arrays are not the interior grids, and it cannot see a fault in the
    solver itself; the Specification asks for it as the check of the imposed
    condition. The allowed value ``RIM_ALLOWED`` is exactly 0: no rounding enters, for
    the rim is written and not computed.

    Melting. ``verify_melting`` requires the largest absolute value of the error in the
    last stage to stay below ``MELT_FRACTION`` of that of the starting error, so that
    the picture shows the error melting away.

    Range. The rim check does not depend on the parameters. The melting check can still
    fail on a wrong solver and cannot fail on a right one for the levels and sweep
    counts that ``Parameters`` accepts with at least its least number of video cycles;
    that was observed over the whole range, not derived from the contraction bound,
    which is on residual norms and not on the largest absolute value of the error.
    """

    MELT_FRACTION: ClassVar[float] = 0.01
    """The fraction of the starting error that the last stage may still show: 1 %."""

    RIM_ALLOWED: ClassVar[float] = 0.0
    """
    The largest absolute value allowed on the rim: exactly 0.

    The rim is written by ``GridLevel.embed`` and not computed, so no rounding enters.
    """

    stages: list[VCycleStage]
    """The recorded stages, the start stage first."""

    @dataclass(frozen=True, slots=True, kw_only=True)
    class Melting:
        """The outcome of the melting check."""

        final: float
        """The largest absolute value of the error in the last stage."""

        allowed: float
        """``MELT_FRACTION`` times the largest absolute value of the starting error."""

        def __post_init__(self) -> None:
            """
            Refuse an allowed value that is not positive.

            :raises ValueError: If ``allowed`` is not positive; a NaN is refused too.
            """
            if not self.allowed > 0.0:
                raise ValueError(f"allowed must be positive, got {self.allowed}")

    def __post_init__(self) -> None:
        """
        Refuse an empty list of stages.

        :raises ValueError: If ``stages`` is empty.
        """
        if not self.stages:
            raise ValueError("there is no stage to check")

    def verify_rim(self) -> float:
        """
        Check that the rim of every stage is exactly zero.

        :returns: The largest absolute value on any rim, 0.0 when the check passes.
        :raises RuntimeError: If a rim value is not 0, or is NaN; the message names
            the stage and the value.
        """
        worst = 0.0
        for index, stage in enumerate(self.stages):
            fine = GridLevel(level=round(math.log2(stage.iterate.shape[0] + 1)))
            for name, grid, values in (
                ("values", GridLevel(level=stage.level), stage.values),
                ("iterate", fine, stage.iterate),
            ):
                padded = grid.embed(values)
                rim = np.concatenate(
                    [padded[0], padded[-1], padded[1:-1, 0], padded[1:-1, -1]]
                )
                largest = float(np.max(np.abs(rim)))
                # Written as a negation, so that a NaN on the rim fails the check.
                if not largest <= self.RIM_ALLOWED:
                    raise RuntimeError(
                        f"rim check failed: the {name} of stage {index} "
                        f"({stage.kind.value}, level {stage.level}) are {largest:.3e} "
                        f"on the rim of the square, which must be at most "
                        f"{self.RIM_ALLOWED}"
                    )
                worst = max(worst, largest)
        return worst

    def verify_melting(self) -> Melting:
        """
        Check that the error has melted in the last stage.

        :returns: The largest absolute value of the last error and the allowed one.
        :raises RuntimeError: If the largest absolute value of the last error is not
            below ``MELT_FRACTION`` of that of the starting error; a NaN fails.
        """
        start = float(np.max(np.abs(np.asarray(self.stages[0].iterate))))
        final = float(np.max(np.abs(np.asarray(self.stages[-1].iterate))))
        allowed = self.MELT_FRACTION * start
        # Written as a negation, so that a NaN error fails the check.
        if not final < allowed:
            raise RuntimeError(
                f"melting check failed: the error is still {final:.3e} in the last "
                f"stage, the allowed value is {allowed:.3e}; the solver needs more "
                "V-cycles, or is wrong"
            )
        return self.Melting(final=final, allowed=allowed)
