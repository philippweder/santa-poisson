import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from advent.solids.surface_mesh import SurfaceMesh


@dataclass(frozen=True, slots=True, kw_only=True)
class GeometryCheck:
    """
    The check that the surface of the tree is closed, outward and one solid.

    Three tests, the first two exact integer tests, with no tolerance. Take each
    triangle as three directed edges, in the order of its corners.

    Closed and consistently oriented: no directed edge occurs twice, and the reverse of
    every directed edge occurs. Then each undirected edge lies in exactly two
    triangles, which traverse it in opposite directions. For two triangles that share
    an edge, traversing it in opposite directions is what it means to be oriented
    alike; and an edge with one triangle, or with three or more, breaks one of the two
    conditions. The argument takes every triangle to have three distinct vertices,
    which is not tested. A cone that is not fused leaves an internal face whose rim
    edge lies in three or four triangles, which the first condition refuses; cones
    that are not joined at all leave one closed surface each, which the Euler test
    refuses, since their characteristics add up to more than 2.

    Euler characteristic 2: with ``V`` vertices that a triangle uses, ``E`` edges and
    ``F`` triangles, ``V - E + F = 2``, that of a sphere, which the tree is. With the
    previous test ``E = 3F / 2``, so this is an integer count too. The characteristics
    of separate components add, so the test does not by itself exclude a sphere
    together with a torus: it refuses the surfaces that a fusing failure can produce
    here, and does not prove that the surface is connected.

    Outward: the signed volume ``(1/6) Σ p0 · cross(p1, p2)`` over the triangles is the
    volume that the surface encloses by the divergence theorem when the normals point
    out, and its negative when they point in. It must be positive, and within
    ``VOLUME_MARGIN_FACTOR`` times the leading-order volume that facets lose against
    the curved walls of the exact solid, ``π / 6 · size² · height``. Every horizontal
    section of a curved wall is a polygon with edges of length at most ``size``
    inscribed in a circle, and a polygon of ``n`` edges of length ``h`` inscribed in
    a circle of radius ``r`` has an area short of the disc by
    ``π r² - (n / 2) r² sin(2π / n)``, which is ``π h² / 6`` to leading order in
    ``h / r``, whatever ``r`` is. The sections stack to the height of the tree, and
    flat faces lose nothing. The factor is a heuristic: it allows for edges longer
    than ``size``, since gmsh only caps their target length, and for sections that
    cut the cone through the triangles and not through their vertices. On the default
    tree, from a size of about a twelfth of the height up, the margin exceeds the
    volume of the top cone, so this test alone then cannot see a missing cone; the two
    exact tests still do.

    Precision contract: ``float64``; the signed volume sums about ``F`` terms, whose
    rounding is far below the margin.
    """

    VOLUME_MARGIN_FACTOR: ClassVar[float] = 2.0
    """
    The factor on the volume the facets lose, which the signed volume may differ by.

    A heuristic: the margin goes with the square of the edge length, so 2 allows
    edges about 1.4 times the cap. See the class docstring for what it cannot see.
    """

    EULER_CHARACTERISTIC: ClassVar[int] = 2
    """The Euler characteristic of a sphere."""

    surface: SurfaceMesh
    """The triangle mesh of the tree."""

    volume: float
    """The volume of the fused solid that gmsh reports, which the surface bounds."""

    size: float
    """The cap on the target edge length that the surface was made with."""

    @dataclass(frozen=True, slots=True, kw_only=True)
    class Result:
        """The outcome of the check."""

        euler_characteristic: int
        """The Euler characteristic of the surface."""

        signed_volume: float
        """The volume the surface encloses, by the divergence theorem."""

        volume_difference: float
        """The distance from the signed volume to the volume of the solid."""

        allowed: float
        """The largest volume difference that the facets explain."""

    def __post_init__(self) -> None:
        """
        Refuse a volume or a size that is not finite and positive.

        :raises ValueError: If ``volume`` or ``size`` is not finite and positive.
        """
        for name, value in (("volume", self.volume), ("size", self.size)):
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(f"{name} must be finite and positive, got {value}")

    def run(self) -> Result:
        """
        Test the surface, and return what was measured.

        :returns: The Euler characteristic, the signed volume, its distance from the
            volume of the solid and the allowed distance.
        :raises RuntimeError: If a directed edge occurs twice, if a directed edge has
            no reverse, if the Euler characteristic is not 2, if the signed volume
            is not positive, or if it is farther from the volume of the solid than
            the facets explain.
        """
        triangles = self.surface.triangles
        points = self.surface.points
        directed = np.concatenate(
            [triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]
        )
        count = points.shape[1]
        forward = np.unique(directed[:, 0] * count + directed[:, 1])
        backward = np.unique(directed[:, 1] * count + directed[:, 0])
        if forward.size != directed.shape[0]:
            raise RuntimeError(
                "geometry check failed: "
                f"{directed.shape[0] - forward.size} directed edges occur in more "
                "than one triangle, so the surface has an edge with three or more "
                "triangles or two triangles oriented against each other; allowed 0"
            )
        if not np.array_equal(forward, backward):
            raise RuntimeError(
                "geometry check failed: "
                f"{np.setxor1d(forward, backward).size // 2} directed edges have no "
                "reverse, so the surface has an edge with a single triangle; "
                "allowed 0"
            )

        vertex_count = np.unique(triangles).size
        euler = vertex_count - directed.shape[0] // 2 + triangles.shape[0]
        if euler != self.EULER_CHARACTERISTIC:
            raise RuntimeError(
                f"geometry check failed: the Euler characteristic is {euler}, "
                f"it must be {self.EULER_CHARACTERISTIC}"
            )

        corners = points.T[triangles]
        signed = float(
            np.einsum(
                "ij,ij->i", corners[:, 0], np.cross(corners[:, 1], corners[:, 2])
            ).sum()
            / 6.0
        )
        # Written as a negation, so that a NaN volume fails.
        if not signed > 0.0:
            raise RuntimeError(
                f"geometry check failed: the signed volume is {signed:.6e}, which is "
                "not positive, so the surface is oriented inward"
            )
        height = float(points[2].max() - points[2].min())
        allowed = self.VOLUME_MARGIN_FACTOR * math.pi / 6.0 * self.size**2 * height
        difference = abs(signed - self.volume)
        if not difference <= allowed:
            raise RuntimeError(
                f"geometry check failed: the signed volume {signed:.6e} differs from "
                f"the volume of the solid {self.volume:.6e} by {difference:.3e}, "
                f"the allowed difference is {allowed:.3e}"
            )
        return self.Result(
            euler_characteristic=euler,
            signed_volume=signed,
            volume_difference=difference,
            allowed=allowed,
        )
