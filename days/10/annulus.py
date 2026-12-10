import math
from dataclasses import dataclass
from typing import ClassVar, Self

from igakit.cad import circle, ruled
from igakit.nurbs import NURBS


@dataclass(frozen=True, slots=True, kw_only=True)
class Annulus:
    """
    The annulus ``r_i <= r <= r_o`` as a quadratic NURBS surface, cut into elements.

    The first parameter runs once round the circle, from the seam at the angle 0 to
    the seam again, and the second from the inner circle to the outer one. The surface
    is exact: the circle of igakit is the rational quadratic arc, in four quarters
    joined at knots of multiplicity 2 and with the weight ``√2 / 2`` at the corners
    of the control polygon; ``ruled`` joins two such circles with the same weights, so
    the point at the parameters ``(s, t)`` is ``((1 - t) r_i + t r_o)`` times the
    point of the unit circle at ``s``. Degree elevation and knot insertion leave a
    NURBS surface unchanged, so the refined surface is the same annulus.

    The ruled surface is linear across the ring, which would cap the error of a
    solution at order 2 whatever the angular resolution, so it is elevated to degree
    2 there. Both directions are then quadratic, and the expected order of the
    error in the L² norm is 3.
    """

    QUARTERS: ClassVar[int] = 4
    """The arcs of igakit's circle; the angular elements are a multiple of this."""

    inner_radius: float
    """The radius ``r_i`` of the inner circle."""

    outer_radius: float
    """The radius ``r_o`` of the outer circle."""

    angular_elements: int
    """The elements along the circle; a multiple of ``QUARTERS``."""

    radial_elements: int
    """The elements across the ring."""

    def __post_init__(self) -> None:
        """
        Refuse radii and element counts that do not describe a ring.

        :raises ValueError: If the radii are not finite with ``0 < inner < outer``,
            ``angular_elements`` is not a positive multiple of ``QUARTERS``, or
            ``radial_elements`` is below 1.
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
        if self.angular_elements <= 0 or self.angular_elements % self.QUARTERS:
            raise ValueError(
                f"angular_elements must be a positive multiple of {self.QUARTERS}, "
                f"got {self.angular_elements}"
            )
        if self.radial_elements < 1:
            raise ValueError(
                f"radial_elements must be at least 1, got {self.radial_elements}"
            )

    def coarsened(self, halvings: int) -> Self:
        """
        Return the same annulus with each element count halved ``halvings`` times.

        :param halvings: How many times to halve; zero returns an equal annulus.
        :returns: The coarser annulus.
        :raises ValueError: If ``halvings`` is negative, or an element count is not
            divisible by ``2 ** halvings``, or the coarser angular count is not a
            multiple of ``QUARTERS``.
        """
        if halvings < 0:
            raise ValueError(f"halvings must not be negative, got {halvings}")

        factor = 2**halvings
        if self.angular_elements % factor or self.radial_elements % factor:
            raise ValueError(
                f"{self.angular_elements} by {self.radial_elements} elements cannot "
                f"be halved {halvings} times"
            )
        return type(self)(
            inner_radius=self.inner_radius,
            outer_radius=self.outer_radius,
            angular_elements=self.angular_elements // factor,
            radial_elements=self.radial_elements // factor,
        )

    def nurbs(self) -> NURBS:
        """
        Build the surface in igakit, quadratic in both directions.

        :returns: The surface, with ``angular_elements`` by ``radial_elements``
            elements. The first knot vector keeps the knots of multiplicity 2 of the
            quarter arcs, so a function of the space is only continuous across them.
        """
        surface = ruled(
            circle(radius=self.inner_radius), circle(radius=self.outer_radius)
        )
        surface.elevate(1, 1)
        # The four corners of the quarters already carry a knot each.
        quarter = self.angular_elements // self.QUARTERS
        surface.refine(
            0,
            [
                index / self.angular_elements
                for index in range(1, self.angular_elements)
                if index % quarter
            ],
        )
        surface.refine(
            1,
            [index / self.radial_elements for index in range(1, self.radial_elements)],
        )
        return surface
