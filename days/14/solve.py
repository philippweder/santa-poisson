"""Solve the Laplace equation inside the letters NOEL by walk on spheres."""

import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import jax
import numpy as np
import shapely
import tyro
from numpy.typing import NDArray

from advent.export.image_exporter import ImageExporter
from advent.shapes.noel import Noel
from advent.shapes.shape import Shape
from advent.style.style import Style
from disc_check import DiscCheck
from festive_stripes import FestiveStripes
from letter_boundary import LetterBoundary
from unit_data_check import UnitDataCheck
from walk_figure import WalkFigure
from walk_on_spheres import WalkOnSpheres

jax.config.update("jax_enable_x64", True)

logger = logging.getLogger(__name__)
"""The logger of this script."""


@dataclass(frozen=True, slots=True, kw_only=True)
class Parameters:
    """The parameters of one run of this script."""

    MIN_GRID: ClassVar[int] = 64
    """
    The smallest grid: points along the longer side of the word.

    A stroke is about 0.06 of that side, so this grid puts about four points across a
    stroke, a coarser one fewer, and the picture is not smooth. A choice.
    """

    MAX_EPSILON: ClassVar[float] = 5e-3
    """
    The largest stopping distance, about a tenth of a stroke of a letter.

    A stroke is about 0.06 wide when the longer side of the word is 1. A choice.
    """

    SKETCHES: ClassVar[int] = 5
    """The number of walks from one point that the left panel draws."""

    output_dir: Path = Path(__file__).resolve().parent / "output"
    """The folder the figure and its preview are written to."""

    grid: int = 160
    """The number of grid points along the longer side of the word, which is 1 long."""

    walks: int = 3000
    """The number of walks for each grid point."""

    epsilon: float = 1e-4
    """
    The distance to the boundary at which a walk stops, in lengths of the word.

    The bias is about ``epsilon`` times the gradient of the solution: a heuristic. The
    data has gradient up to 2π, and the solution more at the reentrant corners.
    """

    max_steps: int = 500
    """
    The number of jumps after which a walk is counted as capped and left out.

    A jump near a wall lands between 0 and twice as far from it, so the jumps needed
    grow with the logarithm of the stroke over ``epsilon``. A heuristic far above.
    """

    seed: int = 14
    """The seed of the ``jax.random`` key of the run."""

    def __post_init__(self) -> None:
        """
        Refuse a grid that is too coarse and walks that cannot give an estimate.

        :raises ValueError: If ``grid`` is below ``MIN_GRID``, ``walks`` is below
            ``WalkOnSpheres.MIN_WALKS``, ``epsilon`` is not in ``(0, MAX_EPSILON]``,
            ``max_steps`` is below 1 or ``seed`` is not in ``[0, 2**32)``.
        """
        if self.grid < self.MIN_GRID:
            raise ValueError(f"grid must be at least {self.MIN_GRID}, got {self.grid}")
        if self.walks < WalkOnSpheres.MIN_WALKS:
            raise ValueError(
                f"walks must be at least {WalkOnSpheres.MIN_WALKS}, got {self.walks}"
            )
        if not (math.isfinite(self.epsilon) and 0.0 < self.epsilon <= self.MAX_EPSILON):
            raise ValueError(
                f"epsilon must be in (0, {self.MAX_EPSILON}], got {self.epsilon}"
            )
        if self.max_steps < 1:
            raise ValueError(f"max_steps must be at least 1, got {self.max_steps}")
        if not 0 <= self.seed < 2**32:
            raise ValueError(f"seed must be in [0, 2**32), got {self.seed}")


def _grid(
    letters: Sequence[Shape], size: int
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    tuple[float, float, float, float],
    list[NDArray[np.bool_]],
]:
    """
    Lay a grid of cell centres over the four shapes and find the cells inside each.

    :param letters: The four letters.
    :param size: The number of cells along the longer side of the word.
    :returns: The two coordinate arrays of the cell centres, each of shape
        ``(ny, nx)``, the extent ``(left, right, bottom, top)`` of the cells, and for
        each letter the mask of the cells whose centre lies inside it.
    """
    bounds = np.array([letter.bounds for letter in letters])
    left, bottom = bounds[:, 0].min(), bounds[:, 1].min()
    right, top = bounds[:, 2].max(), bounds[:, 3].max()
    step = max(right - left, top - bottom) / size
    columns = math.ceil((right - left) / step)
    rows = math.ceil((top - bottom) / step)
    x, y = np.meshgrid(
        left + (np.arange(columns) + 0.5) * step,
        bottom + (np.arange(rows) + 0.5) * step,
    )
    masks = [shapely.contains_xy(letter.polygon, x, y) for letter in letters]
    extent = (left, left + columns * step, bottom, bottom + rows * step)
    return x, y, extent, masks


def _sketches(
    letter: Shape,
    problem: WalkOnSpheres.Problem,
    *,
    walk: WalkOnSpheres,
    key: jax.Array,
) -> list[NDArray[np.float64]]:
    """
    Run a few walks from the middle of the left stroke of the O, to draw them.

    :param letter: The O: a polygon with one hole.
    :param problem: The region of ``letter`` and the data.
    :param walk: The estimator, as the picture uses it.
    :param key: The key, split into one for each path.
    :returns: The positions of each path, shape ``(m, 2)`` each.
    """
    left, bottom, _, top = letter.bounds
    hole_left = letter.polygon.interiors[0].bounds[0]
    start = np.array([0.5 * (left + hole_left), 0.5 * (bottom + top)])
    return [
        walk.path(problem=problem, start=start, key=one)
        for one in jax.random.split(key, Parameters.SKETCHES)
    ]


def main(params: Parameters) -> None:
    """
    Solve ``Δu = 0`` in each letter of NOEL by walk on spheres and draw the estimate.

    The two sanity checks run first, the statistical check on a disc and then the
    exactness check for the data 1, and a failure of either stops the run before any
    file is written.

    :param params: The parameters of the run.
    :raises RuntimeError: If the estimate on the disc misses the exact solution by more
        than ``DiscCheck`` allows, if the estimate for the data 1 is not 1 within the
        rounding bound of ``UnitDataCheck``, or if more than a thousandth of the walks
        at a point hit the cap.
    """
    logger.info("running with %s", params)

    letters = Noel().letters()
    boundaries = [LetterBoundary.from_shape(letter) for letter in letters]
    walk = WalkOnSpheres(epsilon=params.epsilon, max_steps=params.max_steps)
    disc_key, unit_key, estimate_key, sketch_key = jax.random.split(
        jax.random.key(params.seed), 4
    )
    x, y, extent, masks = _grid(letters, params.grid)
    points = [np.stack([x[mask], y[mask]], axis=1) for mask in masks]

    disc_ratio = DiscCheck(walk=walk, key=disc_key).run()
    logger.info(
        "the disc check passed: largest error is %.3f of the allowed one", disc_ratio
    )
    unit_data_check = UnitDataCheck(
        walk=walk, boundaries=boundaries, points=points, key=unit_key
    )
    unit_error = unit_data_check.run()
    logger.info(
        "the exactness check passed: largest difference from 1 is %.3e of %.3e allowed",
        unit_error,
        unit_data_check.allowed_error,
    )

    data = FestiveStripes()
    problems = [
        WalkOnSpheres.Problem(boundary=boundary, data=data) for boundary in boundaries
    ]
    estimate = np.full(x.shape, np.nan)
    capped = 0
    for mask, problem, letter_points, key in zip(
        masks,
        problems,
        points,
        jax.random.split(estimate_key, len(letters)),
        strict=True,
    ):
        result = walk.estimate(
            problem=problem, points=letter_points, walks=params.walks, key=key
        )
        estimate[mask] = result.mean
        capped += int(result.capped.sum())
    logger.info("%d walks hit the cap and were left out", capped)

    Style.use()
    figure = WalkFigure(
        letters=letters,
        data=data,
        estimate=estimate,
        extent=extent,
        walks=_sketches(letters[1], problems[1], walk=walk, key=sketch_key),
    ).figure()
    exporter = ImageExporter(output_dir=params.output_dir)
    exporter.png(figure, name="figure.png")
    exporter.preview(source="figure.png", name="preview.png")


if __name__ == "__main__":
    main(tyro.cli(Parameters))
