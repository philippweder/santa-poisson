import math
from dataclasses import dataclass
from typing import ClassVar

import jax
import numpy as np
import shapely

from advent.shapes.shape import Shape
from disc_arc import DiscArc
from letter_boundary import LetterBoundary
from walk_on_spheres import WalkOnSpheres

jax.config.update("jax_enable_x64", True)


@dataclass(frozen=True, slots=True, kw_only=True)
class DiscCheck:
    """
    The statistical check of day 14: the walks on a polygonal disc, against a solution.

    The walk code of the picture runs on a regular polygon with ``4 * QUARTER_SIDES``
    sides inscribed in the circle of radius ``RADIUS``, with the data ``DiscArc``: the
    indicator of an arc. The exact solution of ``Δu = 0`` in the disc with that data is
    the harmonic measure of the arc, which ``DiscArc.exact`` integrates by quadrature.
    Unlike a harmonic polynomial, it depends on the domain. A walk that overrates the
    distance to the boundary leaves the disc, and then it does not stop: the walks hit
    the cap and ``WalkOnSpheres.estimate`` raises, before any comparison is made. The
    comparison below catches a walk that stops and is biased, for instance one whose
    jumps do not cover the whole circle.

    At each of the ``POINTS`` the estimate ``m`` of ``WALKS`` walks must satisfy
    ``|m - u| <= Z s / sqrt(n) + (ε + h) G + q``. Here ``u`` is the exact solution,
    ``s`` the sample standard deviation and ``n`` the number of walks that stopped, so
    ``s / sqrt(n)`` is the standard error of ``m``, which is nearly normal for ``n`` in
    the thousands by the central limit theorem. ``Z`` is the multiple of it, from the
    confidence in the docstring of ``Z``. The second term is the bias. The walk reads
    the data at the boundary point nearest to the place where it stopped, at most
    ``ε`` from it, so it errs by about ``ε`` times the gradient of ``u``, and the
    polygon lies within the sagitta ``h = R (1 - cos(π / N))`` of the circle, which
    moves the boundary by that much. ``G`` is the largest norm of the gradient of ``u``
    over the ``POINTS``, so the bias term is a first-order estimate and a heuristic,
    not a bound: the gradient of the harmonic measure is larger near the ends of the
    arc than at the points, where the data jumps. The test points are not near the
    ends, and the bias term is far below the statistical one, so it does not decide
    the verdict. The last term ``q`` is the error estimate of the quadrature.
    """

    RADIUS: ClassVar[float] = 0.5
    """The radius ``R`` of the disc, the half width of the word of the picture."""

    QUARTER_SIDES: ClassVar[int] = 64
    """
    The segments that approximate a quarter of the circle.

    The sagitta ``h`` of the polygon is about ``7.5e-5`` of the radius, far below the
    statistical error. A choice.
    """

    ARC: ClassVar[tuple[float, float]] = (math.pi / 3.0, math.pi)
    """The angles in which the data is 1; an arc of a third of the circle."""

    POINTS: ClassVar[tuple[tuple[float, float], ...]] = (
        (0.0, 0.0),
        (0.6, 2.0 * math.pi / 3.0),
        (0.6, 5.0 * math.pi / 3.0),
        (0.5, 0.0),
    )
    """
    The test points as a fraction of the radius and a polar angle.

    The centre, a point on the side of the arc, one opposite and one at half the radius.
    The solution is far from 0 and 1 there, so the sample deviation is not small.
    """

    WALKS: ClassVar[int] = 20000
    """The walks for each point: ``s / sqrt(n)`` is then about 0.003."""

    Z: ClassVar[float] = 3.7
    """
    The multiple of the standard error that is accepted, a choice of confidence.

    A normal error exceeds it with chance ``erfc(Z / sqrt(2))``, about ``2.2e-4``, so
    by Bonferroni the false alarm over ``POINTS`` is below ``FAMILY_ERROR``.
    """

    FAMILY_ERROR: ClassVar[float] = 1e-3
    """The chance, by choice, that a correct walk fails the check at some point."""

    walk: WalkOnSpheres
    """The estimator, as the picture uses it."""

    key: jax.Array
    """The ``jax.random`` key of the check."""

    def __post_init__(self) -> None:
        """
        Refuse a ``Z`` too small for the Bonferroni correction over the points.

        :raises ValueError: If ``len(POINTS) * erfc(Z / sqrt(2))`` is above
            ``FAMILY_ERROR``.
        """
        family = len(self.POINTS) * math.erfc(self.Z / math.sqrt(2.0))
        if not family <= self.FAMILY_ERROR:
            raise ValueError(
                f"Z={self.Z} gives a family error of {family:.3e} over "
                f"{len(self.POINTS)} points, above {self.FAMILY_ERROR}"
            )

    def run(self) -> float:
        """
        Estimate the harmonic measure of the arc at the test points and compare.

        :returns: The largest ratio of the measured error to the allowed one.
        :raises RuntimeError: If the error at a point is larger than the allowed one,
            or is NaN, naming the point, the estimate, the exact value, the measured
            error and the allowed one.
        """
        sides = 4 * self.QUARTER_SIDES
        disc = Shape(
            polygon=shapely.Point(0.0, 0.0).buffer(
                self.RADIUS, quad_segs=self.QUARTER_SIDES
            )
        )
        sagitta = self.RADIUS * (1.0 - math.cos(math.pi / sides))
        arc = DiscArc(radius=self.RADIUS, start=self.ARC[0], end=self.ARC[1])
        points = np.array(
            [
                self.RADIUS * fraction * np.array([math.cos(angle), math.sin(angle)])
                for fraction, angle in self.POINTS
            ]
        )
        exact = [arc.exact(point) for point in points]
        gradient = max(value.gradient_norm for value in exact)

        estimate = self.walk.estimate(
            problem=WalkOnSpheres.Problem(
                boundary=LetterBoundary.from_shape(disc), data=arc
            ),
            points=points,
            walks=self.WALKS,
            key=self.key,
        )
        worst = 0.0
        for index, value in enumerate(exact):
            measured = abs(float(estimate.mean[index]) - value.value)
            allowed = (
                self.Z * float(estimate.std[index]) / math.sqrt(estimate.stopped[index])
                + (self.walk.epsilon + sagitta) * gradient
                + value.quadrature_error
            )
            # Written as a negation, so that a NaN estimate fails the check.
            if not measured <= allowed:
                raise RuntimeError(
                    "the walk on the disc is wrong at the point "
                    f"{points[index]}: estimate {estimate.mean[index]:.6f}, exact "
                    f"{value.value:.6f}, measured error {measured:.3e}, allowed "
                    f"{allowed:.3e}"
                )
            worst = max(worst, measured / allowed)
        return worst
