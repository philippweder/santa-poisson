import math
from dataclasses import dataclass
from typing import ClassVar, Self

import shapely

from advent.shapes.shape import Shape


@dataclass(frozen=True, slots=True, kw_only=True)
class ArchedWindow:
    """
    An arched window: a square topped by a half disc as wide as the square.

    The half disc is a polygon with vertices on its circle, so the window is convex.
    The shape is built unit-wide and then normalised, so its height is 1 and its width
    is two thirds.
    """

    ARCH_RADIUS: ClassVar[float] = 1.0 / 3.0
    """The radius of the arch of the normalised window: half of its width."""

    quad_segs: int = 16
    """The number of segments that approximate a quarter of the arch circle."""

    def __post_init__(self) -> None:
        """
        Refuse an arch without segments.

        :raises ValueError: If ``quad_segs`` is below 1.
        """
        if self.quad_segs < 1:
            raise ValueError(f"quad_segs must be at least 1, got {self.quad_segs}")

    @classmethod
    def from_mesh_size(cls, size: float) -> Self:
        """
        Return the window whose arch segments are no longer than an edge length.

        The mesher splits a polygon edge longer than ``size`` into collinear edges, so
        an arch with fewer segments than this would be traced as a coarse polygon
        rather than a round arch. A mesh cannot be coarser than the polygon edges it
        must follow, so more segments than this would force a finer mesh along the
        arch.

        :param size: The target edge length of the mesh, in the units of ``build``.
        :returns: The window, with the least ``quad_segs`` whose arcs, and so whose
            chords, are at most ``size`` long.
        :raises ValueError: If ``size`` is not positive and finite.
        """
        if not 0.0 < size < math.inf:
            raise ValueError(f"size must be positive and finite, got {size}")

        # A chord is shorter than its arc, and a quarter circle has quad_segs arcs
        # of length (pi / 2) * radius / quad_segs.
        return cls(quad_segs=math.ceil(0.5 * math.pi * cls.ARCH_RADIUS / size))

    def build(self) -> Shape:
        """
        Return the window.

        :returns: The window, its bounding box centred at the origin and its height 1.
        """
        square = shapely.box(-0.5, 0.0, 0.5, 1.0)
        disc = shapely.Point(0.0, 1.0).buffer(0.5, quad_segs=self.quad_segs)
        arch = shapely.intersection(disc, shapely.box(-0.5, 1.0, 0.5, 1.5))
        return Shape.from_geometry(shapely.union_all([square, arch])).normalised()
