import math
from dataclasses import dataclass

import ufl


@dataclass(frozen=True, slots=True, kw_only=True)
class Garland:
    """
    Laplace's equation on a ring with a wavy datum: the wreath and its garland.

    The ring is ``r_i <= r <= r_o``. The solution of ``Δu = 0`` with
    ``u = sin(kθ)`` on the outer circle and ``u = 0`` on the inner circle is, for a
    whole number ``k``,

    ``u = (r^k - r_i^(2k) r^(-k)) / (r_o^k - r_i^(2k) r_o^(-k)) * sin(kθ)``.

    Check. ``r^k sin(kθ)`` is the imaginary part of ``z^k`` and ``r^(-k) sin(kθ)``
    is minus the imaginary part of ``z^(-k)``; both powers are holomorphic away from
    0, so both are harmonic on the ring and so is their combination. At
    ``r = r_i`` the numerator is ``r_i^k - r_i^(2k) r_i^(-k) = 0``, at ``r = r_o`` the
    quotient is 1, and ``sin(kθ)`` vanishes on the ray ``θ = 0``. Because ``k`` is a
    whole number, ``sin(kθ)`` is single-valued and also vanishes at ``θ = 2π``, so
    both edges of the seam carry the value 0. The solution is
    unique by the maximum principle: the difference of two solutions is harmonic and
    zero on the boundary, hence zero.

    The datum is extended into the ring by ``g = (r - r_i) / (r_o - r_i) sin(kθ)``.
    It equals the datum on the outer circle and vanishes on the inner circle and on
    the seam, and it is the function whose projection gives the boundary control
    values. In ``sin(kθ)`` the angle is ``atan2(y, x)``, whose jump of ``2π`` at the
    negative axis does not show, as ``k`` is a whole number.
    """

    inner_radius: float
    """The radius ``r_i`` of the inner circle."""

    outer_radius: float
    """The radius ``r_o`` of the outer circle."""

    waves: int
    """The whole number ``k`` of waves of the garland round the circle."""

    def __post_init__(self) -> None:
        """
        Refuse radii and a wave number that do not give the solution above.

        :raises ValueError: If the radii are not finite with ``0 < inner < outer``, or
            ``waves`` is below 1.
        """
        if not (
            math.isfinite(self.inner_radius)
            and math.isfinite(self.outer_radius)
            and 0.0 < self.inner_radius < self.outer_radius
        ):
            raise ValueError(
                "need finite radii with 0 < inner_radius < outer_radius, got "
                f"{self.inner_radius}, {self.outer_radius}"
            )
        if self.waves < 1:
            raise ValueError(f"waves must be at least 1, got {self.waves}")

    def extension(self, coordinates: ufl.core.expr.Expr) -> ufl.core.expr.Expr:
        """
        Return the extension ``g`` of the datum into the ring.

        :param coordinates: The physical coordinates as a UFL vector.
        :returns: ``g`` as a UFL expression.
        """
        radius = ufl.sqrt(coordinates[0] ** 2 + coordinates[1] ** 2)
        angle = ufl.atan2(coordinates[1], coordinates[0])
        return (
            (radius - self.inner_radius)
            / (self.outer_radius - self.inner_radius)
            * ufl.sin(self.waves * angle)
        )

    def exact(self, coordinates: ufl.core.expr.Expr) -> ufl.core.expr.Expr:
        """
        Return the exact solution ``u``.

        :param coordinates: The physical coordinates as a UFL vector.
        :returns: ``u`` as a UFL expression.
        """
        k = self.waves
        radius = ufl.sqrt(coordinates[0] ** 2 + coordinates[1] ** 2)
        angle = ufl.atan2(coordinates[1], coordinates[0])
        inner = self.inner_radius ** (2 * k)
        scale = self.outer_radius**k - inner * self.outer_radius ** (-k)
        return (radius**k - inner * radius ** (-k)) / scale * ufl.sin(k * angle)
