import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from numpy.typing import NDArray

from laplace_fmm import LaplaceFmm
from light_scatterer import LightScatterer
from lights import Lights


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class GaussCheck:
    """
    The scale check, Gauss's law: the flux out of a sphere is minus the charge.

    With ``φ = Σ_i q_i / (4π |x - x_i|)`` one has ``-Δφ = Σ_i q_i δ_{x_i}``, so the
    outward flux of ``∇φ`` through a sphere that holds every light is ``-Σ_i q_i``.
    ``run`` takes the flux by a quadrature over the sphere of radius ``radius`` around
    ``CENTRE``: ``polar_nodes`` Gauss-Legendre nodes in the cosine of the polar angle
    times ``azimuth_nodes`` equal steps of the azimuth. The gradient comes from a call
    of the multipole method of its own, with ``pgt = 2``, at those nodes. The total
    charge is summed from the charge array before any multipole call. A gradient
    off by a factor ``1 + s`` moves the flux by ``s`` of the charge, which the
    exactness check does not see: it compares the potential at grid points with a sum
    over the same lights, and not the gradient.

    The quadrature error. For a light at distance ``a`` from the centre, on the sphere
    of radius ``R > a``, the normal derivative of its potential is
    ``-(q / (4π R²)) Σ_n (n + 1) s^n P_n(cos ψ)``, with ``s = a / R``, ``ψ`` the angle
    between the node and the light, and ``P_n`` the Legendre polynomial. It is the
    radial derivative of ``1 / |x - y| = Σ_n a^n P_n(cos ψ) / R^(n+1)``, which converges
    uniformly for ``R > a``. The term of index ``n`` is a spherical harmonic of degree
    ``n``, with the exact integral 0 for ``n > 0``. Write ``K`` for ``polar_nodes`` and
    ``M`` for ``azimuth_nodes``. A harmonic ``Y_n^m`` has ``|m| <= n``. The trapezoid
    rule in the azimuth sums ``e^{imϑ}`` to 0 unless ``M`` divides ``m``; and the
    Gauss-Legendre rule is exact for polynomials in ``cos θ`` of degree up to
    ``2K - 1``, which ``Y_n^0`` is for ``n < 2K``. So the quadrature of every term of
    degree ``n`` with ``0 < n < N``, ``N = min(M, 2K)``, is its exact integral 0. The
    weights are positive and sum to the area ``4π R²`` of the sphere, so the error on a
    function is at most twice the area times its largest absolute value. The terms
    from ``n = N`` on have a sum of absolute values of at most
    ``(q / (4π R²)) Σ_{n >= N} (n + 1) s^n``, so the error of the flux is at most
    ``2 q s^N (N + 1 - N s) / (1 - s)²``. Summed over the lights and bounded with the
    largest ``s``, the relative error is at most ``quadrature_bound``.

    The error of the multipole call. The normal derivative has one sign at every node,
    for a light inside the sphere, so the sum of the absolute values of its terms is
    the flux. The method is asked for a relative error ``eps`` over all the nodes in a
    norm, which for nodes and weights of about equal size is a relative error of the
    flux of about ``eps``; ``EPS_FACTOR`` is a heuristic margin on that.

    Valid for ``eps`` in the range of ``LaplaceFmm`` and for a sphere that holds the
    lights with a ``quadrature_bound`` of at most ``MAX_QUADRATURE_BOUND``: the allowed
    relative error is then at most ``MAX_QUADRATURE_BOUND`` plus ``EPS_FACTOR`` times
    the largest ``eps``, well below the scale error that the check is there to see.
    """

    CENTRE: ClassVar[tuple[float, float, float]] = (0.0, 0.0, 0.5)
    """The centre of the sphere, on the axis of the tree at half its height."""

    SOURCE_REACH: ClassVar[float] = math.hypot(0.07, 0.5) + LightScatterer.OFFSET
    """
    The largest distance of a light from ``CENTRE``; ``run`` checks the lights for it.

    The foot rim of the trunk, radius 0.07, is the tree's farthest point, at
    ``hypot(0.07, 0.5)``; a light is the offset farther out at most.
    """

    MAX_QUADRATURE_BOUND: ClassVar[float] = 1e-4
    """The largest relative quadrature error allowed; a policy limit of this day."""

    EPS_FACTOR: ClassVar[float] = 10.0
    """
    The factor on ``eps`` in the allowed relative error; a heuristic.

    The method is asked for ``eps`` in a norm over all the nodes and not for the
    flux, and the flux weighs the nodes unevenly: ten is a margin, not a derivation.
    """

    SMALLEST_SCALE_ERROR: ClassVar[float] = 1e-3
    """
    The relative scale error the check must be able to see: 0.1 %.

    A policy choice of this day: the allowed relative error is refused if it is not
    below it.
    """

    lights: Lights
    """The point charges, all inside the sphere."""

    eps: float
    """The relative precision requested of the multipole call."""

    radius: float
    """The radius of the sphere."""

    polar_nodes: int
    """The number of Gauss-Legendre nodes in the cosine of the polar angle, ``K``."""

    azimuth_nodes: int
    """The number of equal steps of the azimuth, ``M``."""

    @dataclass(frozen=True, slots=True, kw_only=True)
    class Result:
        """The outcome of the scale check."""

        flux: float
        """The outward flux of the gradient through the sphere, by the quadrature."""

        charge: float
        """The total charge, summed from the charge array."""

        error: float
        """The distance of the flux from minus the charge, over its size."""

        allowed: float
        """The largest relative distance that the check allows."""

    def __post_init__(self) -> None:
        """
        Refuse a sphere or a precision for which the check could miss a scale error.

        :raises ValueError: If ``polar_nodes`` or ``azimuth_nodes`` is not an integer
            of at least 1, ``radius`` is not finite or not above ``SOURCE_REACH``, the
            quadrature bound is above ``MAX_QUADRATURE_BOUND``, or the allowed
            relative error is not below ``SMALLEST_SCALE_ERROR``.
        """
        for name, value in (
            ("polar_nodes", self.polar_nodes),
            ("azimuth_nodes", self.azimuth_nodes),
        ):
            if type(value) is not int or value < 1:
                raise ValueError(
                    f"{name} must be an integer of at least 1, got {value}"
                )
        if not (math.isfinite(self.radius) and self.radius > self.SOURCE_REACH):
            raise ValueError(
                f"radius must be finite and above {self.SOURCE_REACH:.4f}, the reach "
                f"of the lights from the centre, got {self.radius}"
            )
        bound = self.quadrature_bound(
            radius=self.radius,
            polar_nodes=self.polar_nodes,
            azimuth_nodes=self.azimuth_nodes,
        )
        if not bound <= self.MAX_QUADRATURE_BOUND:
            raise ValueError(
                f"the Gauss check's quadrature bound is {bound:.3e} for radius "
                f"{self.radius}, {self.polar_nodes} polar and {self.azimuth_nodes} "
                f"azimuth nodes, above the largest allowed "
                f"{self.MAX_QUADRATURE_BOUND:g}"
            )
        if not self.allowed < self.SMALLEST_SCALE_ERROR:
            raise ValueError(
                f"the Gauss check's allowed relative error {self.allowed:.3e} is not "
                f"below the scale error {self.SMALLEST_SCALE_ERROR:g} it must see; eps "
                f"is {self.eps}"
            )

    @staticmethod
    def quadrature_bound(
        *, radius: float, polar_nodes: int, azimuth_nodes: int
    ) -> float:
        """
        Bound the relative error of the flux quadrature, for any lights in reach.

        See the class docstring for the derivation: ``2 s^N (N + 1 - N s) / (1 - s)²``
        with ``s = SOURCE_REACH / radius`` and ``N = min(azimuth_nodes, 2 K)``, ``K``
        the number of polar nodes.

        :param radius: The radius of the sphere.
        :param polar_nodes: The number of Gauss-Legendre nodes in the cosine of the
            polar angle.
        :param azimuth_nodes: The number of equal steps of the azimuth.
        :returns: The bound, or infinity if the sphere does not hold the lights.
        """
        order = min(azimuth_nodes, 2 * polar_nodes)
        # Written as a negation, so that a NaN radius is refused too. A radius at or
        # below the reach, an infinite one and a node count below 1 have no bound.
        if not (math.isfinite(radius) and radius > GaussCheck.SOURCE_REACH):
            return math.inf
        if order < 1:
            return math.inf
        rho = GaussCheck.SOURCE_REACH / radius
        return 2.0 * rho**order * (order + 1.0 - order * rho) / (1.0 - rho) ** 2

    @property
    def allowed(self) -> float:
        """The largest relative distance of the flux from minus the charge."""
        quadrature = self.quadrature_bound(
            radius=self.radius,
            polar_nodes=self.polar_nodes,
            azimuth_nodes=self.azimuth_nodes,
        )
        return quadrature + self.EPS_FACTOR * self.eps

    def nodes(
        self,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """
        Return the nodes of the quadrature on the sphere, with weights and normals.

        :returns: The nodes, shape ``(3, m)``, the weights
            that sum to the area of the sphere, shape ``(m,)``, and the outward unit
            normals, shape ``(3, m)``, with ``m = polar_nodes * azimuth_nodes``.
        """
        cosines, polar_weights = np.polynomial.legendre.leggauss(self.polar_nodes)
        azimuths = 2.0 * math.pi * np.arange(self.azimuth_nodes) / self.azimuth_nodes
        sines = np.sqrt(1.0 - cosines**2)
        normals = np.stack(
            [
                np.outer(sines, np.cos(azimuths)).ravel(),
                np.outer(sines, np.sin(azimuths)).ravel(),
                np.repeat(cosines, self.azimuth_nodes),
            ]
        )
        weights = (
            self.radius**2
            * (2.0 * math.pi / self.azimuth_nodes)
            * np.repeat(polar_weights, self.azimuth_nodes)
        )
        centre = np.array(self.CENTRE)[:, None]
        return centre + self.radius * normals, weights, normals

    def run(self) -> Result:
        """
        Take the flux of the gradient through the sphere and compare it with the charge.

        :returns: The flux, the charge, their relative difference and the allowed one.
        :raises RuntimeError: If a light is farther from the centre than
            ``SOURCE_REACH``, which the quadrature bound rests on, or the flux is not
            within the allowed relative error of minus the charge; a NaN fails too.
        """
        charge = float(np.sum(self.lights.charges))

        centre = np.array(self.CENTRE)[:, None]
        reach = float(np.max(np.linalg.norm(self.lights.points - centre, axis=0)))
        # Written as a negation, so that a NaN reach fails.
        if not reach <= self.SOURCE_REACH:
            raise RuntimeError(
                f"Gauss check failed: a light is {reach:.6f} from the centre of the "
                f"sphere, farther than the {self.SOURCE_REACH:.6f} that its quadrature "
                "bound assumes"
            )

        points, weights, normals = self.nodes()
        gradient = LaplaceFmm(lights=self.lights, eps=self.eps).gradient(points)
        flux = float(np.sum(weights * np.sum(normals * gradient, axis=0)))

        # The absolute value of the charge, so that a negative total, which
        # PlacementCheck refuses only after this check, cannot make the error negative.
        error = abs(flux + charge) / abs(charge)
        allowed = self.allowed
        # Written as a negation, so that a NaN error fails.
        if not error <= allowed:
            raise RuntimeError(
                f"Gauss check failed: the flux of the gradient out of the sphere is "
                f"{flux:.9e}, minus the charge is {-charge:.9e}, and they differ by a "
                f"relative {error:.3e}; the allowed relative difference is "
                f"{allowed:.3e}"
            )
        return self.Result(flux=flux, charge=charge, error=error, allowed=allowed)
