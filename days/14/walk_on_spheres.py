import math
from dataclasses import dataclass
from functools import partial
from typing import ClassVar, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

from advent.shapes.shape import Shape
from boundary_data import BoundaryData
from letter_boundary import LetterBoundary

jax.config.update("jax_enable_x64", True)


@dataclass(frozen=True, slots=True, kw_only=True)
class WalkOnSpheres:
    """
    The walk-on-spheres estimator of the Dirichlet problem ``Δu = 0``, ``u = g``.

    A walk starts at a point of the region. With ``d`` the distance of the walker to
    the boundary, the disc of radius ``d`` about it lies in the region, and the walker
    jumps to a uniform point on its circle. This repeats until the walker is within
    ``epsilon`` of the boundary, and the walk returns ``g`` at the nearest boundary
    point.

    The mean value property says that a harmonic ``u`` at the centre of a disc in the
    region is the mean of ``u`` over its circle. So ``u`` at the walker is the mean of
    ``u`` at the next place, and by induction ``u`` at the start is the mean of ``u``
    at the stopping place, for a bounded ``u`` and a walk that stops with probability
    1. The walk reads ``g``, the value of ``u`` at the boundary point nearest to the
    stopping place. That differs from ``u`` there by about ``epsilon`` times the
    gradient of ``u``, which is the bias of the estimator. The mean of ``n``
    independent walks adds the statistical error ``s / sqrt(n)``, with ``s`` the sample
    standard deviation of the walks.

    A walk that does not stop within ``max_steps`` jumps is capped, left out of the mean
    and counted. With ``p`` the fraction of capped walks, the mean over the others
    differs from the mean over all by ``p`` times the gap between the mean of the capped
    walks and that of the others, at most ``p`` times the oscillation of ``g``, its
    largest value minus its smallest. ``estimate`` refuses a ``p`` above
    ``MAX_CAPPED_FRACTION``.

    The randomness is a ``jax.random`` key. A walk has a key of its own, and its jump
    ``k`` draws its angle from that key folded with ``k``, so the walks do not depend on
    how the points are batched. The means do, by the rounding of their sums only.
    """

    MAX_CAPPED_FRACTION: ClassVar[float] = 1e-3
    """
    The largest fraction of capped walks at a point that ``estimate`` accepts.

    By the class docstring this moves a mean by at most a thousandth of the oscillation
    of ``g``, a quarter of the step of 256 colours over it. An admitted choice.
    """

    MIN_WALKS: ClassVar[int] = 2
    """The fewest walks for a point: a sample standard deviation needs two."""

    BATCH_LANES: ClassVar[int] = 2**15
    """
    The largest number of walks that ``jax`` runs at once, but for a batch of one point.

    A lane holds a few numbers for each segment of the boundary, so this keeps the
    memory of a batch at a few hundred megabytes for the O. A resource choice.
    """

    @dataclass(frozen=True, slots=True, kw_only=True)
    class Problem:
        """A Dirichlet problem: a region and the data on its boundary."""

        boundary: LetterBoundary
        """The boundary of the region."""

        data: BoundaryData
        """The boundary data ``g``."""

    @dataclass(frozen=True, slots=True, kw_only=True)
    class Estimate:
        """The estimates at a list of points, with the statistics of their walks."""

        mean: NDArray[np.float64]
        """The mean of the data over the walks that stopped, shape ``(n,)``."""

        std: NDArray[np.float64]
        """The sample standard deviation of those walks, ``n - 1`` in the divisor."""

        stopped: NDArray[np.int64]
        """The number of walks that stopped within ``epsilon``, shape ``(n,)``."""

        capped: NDArray[np.int64]
        """The number of walks that hit the cap, shape ``(n,)``."""

    class Walker(NamedTuple):
        """The state of one walk, a tuple so that ``jax`` carries it through a loop."""

        place: jax.Array
        """Where the walker is, shape ``(2,)``."""

        distance: jax.Array
        """The distance from ``place`` to the boundary."""

        nearest: jax.Array
        """The boundary point nearest to ``place``, shape ``(2,)``."""

        steps: jax.Array
        """The number of jumps made."""

    epsilon: float
    """The distance to the boundary at which a walk stops, in coordinate units."""

    max_steps: int
    """The number of jumps after which a walk is capped."""

    def __post_init__(self) -> None:
        """
        Refuse a stopping distance that is not positive and a cap below 1.

        :raises ValueError: If ``epsilon`` is not finite and positive, or ``max_steps``
            is below 1.
        """
        if not (math.isfinite(self.epsilon) and self.epsilon > 0.0):
            raise ValueError(f"epsilon must be finite and positive, got {self.epsilon}")
        if self.max_steps < 1:
            raise ValueError(f"max_steps must be at least 1, got {self.max_steps}")

    def estimate(
        self,
        *,
        problem: Problem,
        points: NDArray[np.float64],
        walks: int,
        key: jax.Array,
    ) -> Estimate:
        """
        Estimate the solution at each of ``points`` as the mean of ``walks`` trials.

        The trials of a place are vmapped, and the places are mapped in batches.

        :param problem: The region and the data.
        :param points: The starting points, shape ``(n, 2)``, inside the region.
        :param walks: The number of walks for each point, at least ``MIN_WALKS``.
        :param key: The ``jax.random`` key; each point and each walk gets a key of its
            own from it.
        :returns: The estimates and their statistics.
        :raises ValueError: If ``points`` does not have shape ``(n, 2)``, or ``walks``
            is below ``MIN_WALKS``.
        :raises RuntimeError: If at some place the fraction of capped trials is above
            ``MAX_CAPPED_FRACTION``, naming the point and the fraction.
        """
        if points.shape[1:] != (Shape.GDIM,):
            raise ValueError(f"points must have shape (n, 2), got {points.shape}")
        if walks < self.MIN_WALKS:
            raise ValueError(f"walks must be at least {self.MIN_WALKS}, got {walks}")

        mean, std, stopped = self._run(
            jnp.asarray(points, dtype=jnp.float64),
            jax.random.split(key, points.shape[0]),
            problem=problem,
            walks=walks,
        )
        capped = walks - np.asarray(stopped, dtype=np.int64)
        worst = int(np.argmax(capped))
        # Written as a negation, so that a NaN fraction fails too.
        if not capped[worst] <= self.MAX_CAPPED_FRACTION * walks:
            raise RuntimeError(
                f"{capped[worst]} of {walks} walks hit the cap of {self.max_steps} "
                f"jumps at the point {points[worst]}, a fraction of "
                f"{capped[worst] / walks:.3e}, above the allowed "
                f"{self.MAX_CAPPED_FRACTION:.3e}"
            )
        return self.Estimate(
            mean=np.asarray(mean, dtype=np.float64),
            std=np.asarray(std, dtype=np.float64),
            stopped=np.asarray(stopped, dtype=np.int64),
            capped=capped,
        )

    def path(
        self, *, problem: Problem, start: NDArray[np.float64], key: jax.Array
    ) -> NDArray[np.float64]:
        """
        Return the places one walk visits, for drawing.

        The walk is the one of ``estimate``, run one jump at a time. The last row is the
        boundary point nearest to the stopping place.

        :param problem: The region and the data.
        :param start: The starting point, shape ``(2,)``, inside the region.
        :param key: The key of the walk.
        :returns: The positions, shape ``(m, 2)``, the first row where the path began.
        :raises RuntimeError: If the walk hits the cap.
        """
        walker = self._start(problem.boundary, jnp.asarray(start, dtype=jnp.float64))
        places = [np.asarray(walker.place)]
        while self._continues(walker):
            walker = self._jump(walker, key=key, boundary=problem.boundary)
            places.append(np.asarray(walker.place))
        # Written as a negation, so that a NaN distance is a failure too.
        if not walker.distance < self.epsilon:
            raise RuntimeError(f"the walk from {start} hit the cap of {self.max_steps}")
        places.append(np.asarray(walker.nearest))
        return np.stack(places)

    @partial(jax.jit, static_argnames=("self", "problem", "walks"))
    def _run(
        self, points: jax.Array, keys: jax.Array, *, problem: Problem, walks: int
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """
        Map ``_point`` over the starting places, a batch at a time.

        :param points: The starting points, shape ``(n, 2)``.
        :param keys: One key for each point, shape ``(n,)``.
        :param problem: The region and the data.
        :param walks: The number of walks for each point.
        :returns: The mean, the standard deviation and the number of stopped trials
            of each place, each of shape ``(n,)``.
        """
        return jax.lax.map(
            partial(self._point, problem=problem, walks=walks),
            (points, keys),
            batch_size=max(1, self.BATCH_LANES // walks),
        )

    def _point(
        self, pair: tuple[jax.Array, jax.Array], *, problem: Problem, walks: int
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """
        Run the trials of one place and reduce them to a mean and a spread.

        :param pair: The starting point, shape ``(2,)``, and the key of the point.
        :param problem: The region and the data.
        :param walks: The number of walks.
        :returns: The mean and the sample standard deviation over the trials that
            stopped, and their number.
        """
        start, key = pair
        values, stopped = jax.vmap(partial(self._walk, start=start, problem=problem))(
            jax.random.split(key, walks)
        )
        count = jnp.sum(stopped)
        mean = jnp.sum(jnp.where(stopped, values, 0.0)) / count
        spread = jnp.sum(jnp.where(stopped, (values - mean) ** 2, 0.0)) / (count - 1)
        return mean, jnp.sqrt(spread), count

    def _walk(
        self, key: jax.Array, *, start: jax.Array, problem: Problem
    ) -> tuple[jax.Array, jax.Array]:
        """
        Run one walk.

        :param key: The key of the walk.
        :param start: The starting point, shape ``(2,)``.
        :param problem: The region and the data.
        :returns: The data at the boundary point nearest to the stopping place, and
            whether the walk stopped within ``epsilon`` before the cap.
        """
        walker = jax.lax.while_loop(
            self._continues,
            partial(self._jump, key=key, boundary=problem.boundary),
            self._start(problem.boundary, start),
        )
        return problem.data.values(walker.nearest), walker.distance < self.epsilon

    @staticmethod
    def _start(boundary: LetterBoundary, place: jax.Array) -> Walker:
        """
        Return the walker at its starting point, before any jump.

        :param boundary: The boundary of the region.
        :param place: The starting point, shape ``(2,)``.
        :returns: The walker.
        """
        distance, nearest = boundary.closest(place)
        return WalkOnSpheres.Walker(
            place=place,
            distance=distance,
            nearest=nearest,
            steps=jnp.zeros((), dtype=jnp.int64),
        )

    def _continues(self, walker: Walker) -> jax.Array:
        """
        Tell whether a walk goes on: it is not yet within ``epsilon`` and not capped.

        :param walker: The state of the walk.
        :returns: Whether to make another jump.
        """
        return (walker.distance >= self.epsilon) & (walker.steps < self.max_steps)

    @staticmethod
    def _jump(walker: Walker, *, key: jax.Array, boundary: LetterBoundary) -> Walker:
        """
        Jump to a uniform place on the largest circle about the current one.

        The angle comes from ``key`` folded with the number of jumps made.

        :param walker: The state of the walk.
        :param key: The key of the walk.
        :param boundary: The boundary of the region.
        :returns: The state after the jump.
        """
        angle = (
            2.0
            * jnp.pi
            * jax.random.uniform(
                jax.random.fold_in(key, walker.steps), dtype=jnp.float64
            )
        )
        place = walker.place + walker.distance * jnp.stack(
            [jnp.cos(angle), jnp.sin(angle)]
        )
        distance, nearest = boundary.closest(place)
        return WalkOnSpheres.Walker(
            place=place, distance=distance, nearest=nearest, steps=walker.steps + 1
        )
