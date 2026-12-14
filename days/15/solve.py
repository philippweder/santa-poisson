"""Melt a snowflake-shaped error with geometric multigrid, and film the V-cycles."""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import jax
import jax.numpy as jnp
import numpy as np
import tyro

from advent.export.image_exporter import ImageExporter
from advent.export.video_exporter import VideoExporter
from advent.style.style import Style
from contraction_check import ContractionCheck
from error_figure import ErrorFigure
from multigrid_solver import MultigridSolver
from sine_mode_check import SineModeCheck
from snowflake_error import SnowflakeError
from stage_check import StageCheck

jax.config.update("jax_enable_x64", True)

logger = logging.getLogger(__name__)
"""The logger of this script."""


@dataclass(frozen=True, slots=True, kw_only=True)
class Parameters:
    """The parameters of one run of this script."""

    MIN_LEVELS: ClassVar[int] = 6
    """
    The fewest grids: below it an arm of the snowflake is about one cell wide.

    ``ContractionCheck`` and ``SineModeCheck`` were run from this many grids up.
    """

    MAX_LEVELS: ClassVar[int] = 10
    """
    The most grids: above it the scale break of ``SineModeCheck`` is not seen.

    The allowed error of its roughest mode grows like ``4**levels``: just below the
    break of 1e-3 here, above it with one more grid; see ``SineModeCheck``.
    """

    MIN_SMOOTHING: ClassVar[int] = 1
    """
    The fewest sweeps before or after the correction that the checks were run with.

    With none on one side the contraction bound of ``ContractionCheck`` fails for one
    sweep on the other and is met only by some larger counts.
    """

    MAX_SMOOTHING: ClassVar[int] = 4
    """The most sweeps before or after the correction that the checks were run with."""

    MIN_CYCLE_CAP: ClassVar[int] = 20
    """
    The smallest cap on the V-cycles of a solve.

    The solves of ``SineModeCheck`` reached their tolerance well within it over the
    accepted levels and sweep counts; how far within is a round margin, a heuristic.
    """

    MAX_CYCLE_CAP: ClassVar[int] = 100
    """The largest cap: a policy, since a larger cap only delays a solve that fails."""

    MIN_VIDEO_CYCLES: ClassVar[int] = 4
    """
    The fewest V-cycles of the video: observed to melt the error, with one to spare.

    ``StageCheck.verify_melting`` checks the melting again at run time.
    """

    MAX_FRAMES: ClassVar[int] = 150
    """The most frames of the video, from the ticket."""

    MIN_SECONDS: ClassVar[float] = 10.0
    """The shortest video, in seconds, from the ticket."""

    MAX_SECONDS: ClassVar[float] = 20.0
    """The longest video, in seconds, from the ticket."""

    output_dir: Path = Path(__file__).resolve().parent / "output"
    """The folder the video, its first frame and its preview are written to."""

    levels: int = 7
    """
    The number of grids; the finest has ``2**levels - 1`` points a side.

    With 10 grids the default ``fps`` makes the video longer than ``MAX_SECONDS``, and
    ``__post_init__`` refuses it: raise ``fps``.
    """

    pre_smoothing: int = 2
    """The number of red-black sweeps before the coarse-grid correction."""

    post_smoothing: int = 2
    """The number of red-black sweeps after it."""

    max_cycles: int = 40
    """The cap on the V-cycles of a solve; reaching it raises ``RuntimeError``."""

    video_cycles: int = 5
    """The number of V-cycles that the video shows."""

    hold_frames: int = 10
    """The number of copies of the last frame, so that the loop restarts cleanly."""

    fps: int = 5
    """The frame rate of the video, in frames per second."""

    def __post_init__(self) -> None:
        """
        Refuse values outside the ranges for which the checks were run.

        :raises ValueError: If ``levels``, a smoothing count, ``max_cycles`` or
            ``video_cycles`` is outside its range, ``hold_frames`` is below 1, or the
            video would have more than ``MAX_FRAMES`` frames or last less than
            ``MIN_SECONDS`` or more than ``MAX_SECONDS``.
        """
        for name, value, low, high, why_low, why_high in (
            (
                "levels",
                self.levels,
                self.MIN_LEVELS,
                self.MAX_LEVELS,
                "a snowflake on fewer grids is too coarse",
                "SineModeCheck cannot see the scale break on more grids",
            ),
            (
                "pre_smoothing",
                self.pre_smoothing,
                self.MIN_SMOOTHING,
                self.MAX_SMOOTHING,
                "ContractionCheck was not run with fewer sweeps",
                "ContractionCheck was not run with more sweeps",
            ),
            (
                "post_smoothing",
                self.post_smoothing,
                self.MIN_SMOOTHING,
                self.MAX_SMOOTHING,
                "ContractionCheck was not run with fewer sweeps",
                "ContractionCheck was not run with more sweeps",
            ),
            (
                "max_cycles",
                self.max_cycles,
                self.MIN_CYCLE_CAP,
                self.MAX_CYCLE_CAP,
                "the solves of SineModeCheck were not run with a smaller cap",
                "a larger cap only delays a solve that fails",
            ),
        ):
            if not low <= value <= high:
                raise ValueError(
                    f"{name} must be in [{low}, {high}], got {value}: "
                    f"{why_low if value < low else why_high}"
                )
        if self.video_cycles < self.MIN_VIDEO_CYCLES:
            raise ValueError(
                f"video_cycles must be at least {self.MIN_VIDEO_CYCLES}, got "
                f"{self.video_cycles}: fewer may leave the error above the limit "
                "of StageCheck.verify_melting"
            )
        if self.hold_frames < 1 or self.fps < 1:
            raise ValueError(
                "hold_frames and fps must be at least 1, got "
                f"{self.hold_frames} and {self.fps}"
            )
        frames = (
            1
            + self.video_cycles * MultigridSolver.stages_per_cycle(self.levels)
            + self.hold_frames
        )
        if frames > self.MAX_FRAMES:
            raise ValueError(
                f"the video would have {frames} frames, at most {self.MAX_FRAMES} "
                "are allowed; lower video_cycles, hold_frames or levels"
            )
        seconds = frames / self.fps
        if not self.MIN_SECONDS <= seconds <= self.MAX_SECONDS:
            raise ValueError(
                f"the video would last {seconds:.1f} s, it must last "
                f"{self.MIN_SECONDS} to {self.MAX_SECONDS} s; change fps"
            )


def main(params: Parameters) -> None:
    """
    Solve ``A_h u = 0`` from a snowflake error by V-cycles, and film the stages.

    The contraction check, the sine mode check, the rim check and the melting check run
    in that order on the solver, and no frame is drawn unless all pass.

    :param params: The parameters of the run.
    :raises RuntimeError: If a check fails or a solve reaches its cycle cap.
    """
    logger.info("running with %s", params)

    solver = MultigridSolver(
        levels=params.levels,
        pre_smoothing=params.pre_smoothing,
        post_smoothing=params.post_smoothing,
        max_cycles=params.max_cycles,
    )
    initial = SnowflakeError(levels=params.levels).sample()

    contraction = ContractionCheck(solver=solver, initial=initial).verify()
    logger.info(
        "contraction check passed: largest ratio %.4f, allowed %.2f",
        contraction.worst,
        contraction.allowed,
    )
    for mode in SineModeCheck(solver=solver).verify():
        logger.info(
            "sine mode check passed for (%d, %d): error %.3e of %.3e allowed, "
            "%d V-cycles",
            mode.k,
            mode.m,
            mode.error,
            mode.allowed,
            mode.cycles,
        )

    stages = solver.record(
        jnp.asarray(initial), solver.finest.zero_values, cycles=params.video_cycles
    )
    checks = StageCheck(stages=stages)
    logger.info("rim check passed: largest rim value %.1f", checks.verify_rim())
    melting = checks.verify_melting()
    logger.info(
        "melting check passed: last error %.3e, allowed %.3e",
        melting.final,
        melting.allowed,
    )

    Style.use()
    start_peak = float(np.max(np.abs(initial)))
    per_cycle = MultigridSolver.stages_per_cycle(params.levels)
    figures = [
        ErrorFigure(
            stage=stage,
            levels=params.levels,
            cycle=0 if index == 0 else (index - 1) // per_cycle + 1,
            cycles=params.video_cycles,
            error_range=start_peak,
        )
        for index, stage in enumerate(stages)
    ]
    first = figures[0].figure()
    frames = [ErrorFigure.pixels(first)]
    frames.extend(ErrorFigure.pixels(figure.figure()) for figure in figures[1:])
    frames.extend([frames[-1]] * params.hold_frames)
    logger.info("%d frames at %d fps", len(frames), params.fps)

    VideoExporter(output_dir=params.output_dir).video(
        frames, name="multigrid.mp4", fps=params.fps
    )
    exporter = ImageExporter(output_dir=params.output_dir)
    exporter.png(first, name="first_frame.png")
    exporter.preview(source="first_frame.png", name="preview.png")


if __name__ == "__main__":
    main(tyro.cli(Parameters))
