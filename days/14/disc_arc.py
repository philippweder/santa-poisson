import math
import warnings
from dataclasses import dataclass
from typing import ClassVar

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray
from scipy.integrate import IntegrationWarning, quad  # pyright: ignore[reportMissingTypeStubs] scipy ships no stubs

from boundary_data import BoundaryData

jax.config.update("jax_enable_x64", True)


@dataclass(frozen=True, slots=True, kw_only=True)
class DiscArc(BoundaryData):
    """
    The indicator of an arc of a circle about the origin, and its harmonic extension.

    The data is 1 where the polar angle ``θ ∈ [0, 2π)`` of the point lies in
    ``[start, end]`` and 0 elsewhere, whatever the radius of the point, so it reads the
    same on a polygon that approximates the circle. The solution of ``Δu = 0`` in the
    disc of radius ``R`` with ``u`` equal to this data on the circle is the harmonic
    measure of the arc, the Poisson integral

    ``u(x) = (1 / 2π) ∫ P(x, θ) dθ`` over the arc, with
    ``P(x, θ) = (R² - |x|²) / |x - y(θ)|²`` and ``y(θ) = R (cos θ, sin θ)``.

    ``exact`` evaluates it, and its gradient, by adaptive quadrature.
    """

    QUADRATURE_TOLERANCE: ClassVar[float] = 2.0**-43
    """
    The absolute and relative accuracy asked of ``quad``, about ``1.1e-13``.

    The integrals are of size a few at most, and the value only has to be far below the
    statistical error of the disc check, so its size is immaterial: a heuristic.
    """

    radius: float
    """The radius ``R`` of the circle."""

    start: float
    """The angle where the arc starts, in [0, 2π)."""

    end: float
    """The angle where the arc ends, in (start, 2π]."""

    @dataclass(frozen=True, slots=True, kw_only=True)
    class Exact:
        """The exact solution at one point."""

        value: float
        """The value ``u(x)``."""

        gradient_norm: float
        """The Euclidean norm of the gradient ``∇u(x)``."""

        quadrature_error: float
        """The error estimate of the quadrature of ``value``, which ``quad`` returns."""

    def __post_init__(self) -> None:
        """
        Refuse a radius that is not positive and an arc that is not inside one turn.

        :raises ValueError: If ``radius`` is not finite and positive, or ``0 <= start <
            end <= 2π`` does not hold.
        """
        if not (math.isfinite(self.radius) and self.radius > 0.0):
            raise ValueError(f"radius must be finite and positive, got {self.radius}")
        if not 0.0 <= self.start < self.end <= 2.0 * math.pi:
            raise ValueError(
                f"need 0 <= start < end <= 2π, got {self.start}, {self.end}"
            )

    def values(self, points: jax.Array) -> jax.Array:
        """
        Return 1 on the arc and 0 elsewhere.

        :param points: The points, shape ``(..., 2)``.
        :returns: The indicator, shape ``points.shape[:-1]``.
        """
        angle = jnp.mod(jnp.arctan2(points[..., 1], points[..., 0]), 2.0 * jnp.pi)
        inside = (angle >= self.start) & (angle <= self.end)
        return jnp.where(inside, 1.0, 0.0)

    def exact(self, point: NDArray[np.float64]) -> Exact:
        """
        Return the harmonic measure of the arc at a place in the disc, and its gradient.

        The integrands are smooth on the arc when ``point`` is not near it, and ``quad``
        adapts to a peak otherwise.

        :param point: The point, shape ``(2,)``, inside the open disc.
        :returns: The value, the norm of the gradient and the quadrature error estimate.
        :raises ValueError: If ``point`` is not inside the open disc.
        :raises IntegrationWarning: If ``quad`` does not reach the accuracy asked.
        """
        x = np.asarray(point, dtype=np.float64)
        # Written as a negation, so that a NaN coordinate is refused too.
        if not self.radius**2 - float(x @ x) > 0.0:
            raise ValueError(f"point must be inside the disc, got {x}")

        # ``quad`` reports trouble only as a warning; it is made an exception here.
        with warnings.catch_warnings():
            warnings.simplefilter("error", IntegrationWarning)
            integrals = [
                quad(
                    self._kernel,
                    self.start,
                    self.end,
                    args=(x, component),
                    epsabs=self.QUADRATURE_TOLERANCE,
                    epsrel=self.QUADRATURE_TOLERANCE,
                )
                for component in range(3)
            ]
        scale = 1.0 / (2.0 * math.pi)
        return self.Exact(
            value=scale * integrals[0][0],
            gradient_norm=scale * math.hypot(integrals[1][0], integrals[2][0]),
            quadrature_error=scale * integrals[0][1],
        )

    def _kernel(self, angle: float, x: NDArray[np.float64], component: int) -> float:
        """
        Return the Poisson kernel for a boundary point, or one entry of its slope.

        With ``y = R (cos θ, sin θ)`` and ``gap = R² - |x|²``, the kernel is
        ``gap / |x - y|²``, and its gradient with respect to ``x`` is
        ``-2 x / |x - y|² - 2 gap (x - y) / |x - y|⁴``.

        :param angle: The angle ``θ`` of the boundary point.
        :param x: The point inside the disc, shape ``(2,)``.
        :param component: 0 for the kernel, 1 and 2 for the first and second component
            of its gradient.
        :returns: The requested number.
        """
        gap = self.radius**2 - float(x @ x)
        away = x - self.radius * np.array([math.cos(angle), math.sin(angle)])
        squared = float(away @ away)
        if component == 0:
            return gap / squared
        index = component - 1
        return float(-2.0 * x[index] / squared - 2.0 * gap * away[index] / squared**2)
