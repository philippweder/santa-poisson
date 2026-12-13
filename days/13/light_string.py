import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import shapely
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class LightString:
    """
    The star and the string of lights of day 13, as point sets for the method.

    The collocation points lie on the boundary of ``polygon`` at equal arc length,
    from its first vertex, ``COLLOCATION_PER_SOURCE`` of them per light. The lights,
    the source points of the method, lie at equal arc length on the exterior of
    ``polygon.buffer(distance)``, from the first vertex of that ring. Shapely draws the
    round corners of the buffer as a polygon, so the lights sit on that polygon: at
    distance ``distance`` from the edges, and within the sagitta of the polygon of the
    circle of radius ``distance`` about a convex corner.
    """

    COLLOCATION_PER_SOURCE: ClassVar[int] = 2
    """The number of collocation points per light, so ``M`` is twice ``N``."""

    MIN_RESOLUTION: ClassVar[int] = 2
    """The fewest grid points per axis: the two ends of the bounding box."""

    @dataclass(frozen=True, slots=True, kw_only=True, eq=False)
    class Grid:
        """A regular grid over the bounding box of the region and its inner nodes."""

        x: NDArray[np.float64]
        """The abscissae of the grid lines, shape ``(R,)``."""

        y: NDArray[np.float64]
        """The ordinates of the grid lines, shape ``(R,)``."""

        inside: NDArray[np.bool_]
        """Whether the node ``(x[j], y[i])`` is strictly inside, shape ``(R, R)``."""

        @property
        def points(self) -> NDArray[np.float64]:
            """The nodes inside, shape ``(K, 2)``, in row-major order of ``inside``."""
            mesh_x, mesh_y = np.meshgrid(self.x, self.y)
            return np.column_stack([mesh_x[self.inside], mesh_y[self.inside]])

    polygon: shapely.Polygon
    """The region: a valid polygon without holes."""

    light_count: int
    """The number ``N`` of lights."""

    distance: float
    """The distance ``d`` of the lights from the region, in coordinate units."""

    def __post_init__(self) -> None:
        """
        Refuse a region with a hole, no lights, or a distance that is not positive.

        :raises ValueError: If ``polygon`` has a hole, ``light_count`` is below 1, or
            ``distance`` is not finite and positive.
        """
        if len(self.polygon.interiors) > 0:
            raise ValueError("the region must have no hole: the lights lie outside it")
        if self.light_count < 1:
            raise ValueError(f"light_count must be at least 1, got {self.light_count}")
        if not (math.isfinite(self.distance) and self.distance > 0.0):
            raise ValueError(f"distance must be positive, got {self.distance}")

    @property
    def centroid(self) -> tuple[float, float]:
        """The centroid of the region, the centre of the polar angle of the data."""
        centre = self.polygon.centroid
        return (centre.x, centre.y)

    @property
    def collocation_count(self) -> int:
        """The number ``M`` of collocation points."""
        return self.COLLOCATION_PER_SOURCE * self.light_count

    @property
    def lights(self) -> NDArray[np.float64]:
        """The lights, shape ``(N, 2)``, in the order of the buffer ring."""
        return self._on_ring(
            self.polygon.buffer(self.distance).exterior, self.light_count
        )

    @property
    def collocation(self) -> NDArray[np.float64]:
        """The collocation points, shape ``(M, 2)``, in the order of the star ring."""
        return self.boundary(self.collocation_count)

    def boundary(self, size: int) -> NDArray[np.float64]:
        """
        Return points of the boundary of the region at equal arc length.

        The point ``i`` lies at arc length ``i L / size`` from the first vertex, with
        ``L`` the perimeter, so a ``size`` that is a multiple of another gives a set
        that holds the smaller one, to rounding.

        :param size: The number of points, at least 1.
        :returns: The points, shape ``(size, 2)``, in the order of the boundary ring.
        :raises ValueError: If ``size`` is below 1.
        """
        if size < 1:
            raise ValueError(f"size must be at least 1, got {size}")
        return self._on_ring(self.polygon.exterior, size)

    def interior_grid(self, *, resolution: int) -> Grid:
        """
        Return a regular grid over the bounding box, with the nodes strictly inside.

        The grid has ``resolution`` nodes along each axis, the corners of the box
        included, so its spacing along each axis is the side of the box over
        ``resolution - 1``.

        :param resolution: The number of grid nodes along each axis, at least 2.
        :returns: The grid.
        :raises ValueError: If ``resolution`` is below ``MIN_RESOLUTION``.
        """
        if resolution < self.MIN_RESOLUTION:
            raise ValueError(
                f"resolution must be at least {self.MIN_RESOLUTION}, got {resolution}"
            )
        min_x, min_y, max_x, max_y = self.polygon.bounds
        x = np.linspace(min_x, max_x, resolution)
        y = np.linspace(min_y, max_y, resolution)
        mesh_x, mesh_y = np.meshgrid(x, y)
        inside = shapely.contains_xy(self.polygon, mesh_x, mesh_y)
        return self.Grid(x=x, y=y, inside=inside)

    @staticmethod
    def _on_ring(ring: shapely.LinearRing, size: int) -> NDArray[np.float64]:
        """
        Return points of a closed curve at equal arc length from its first vertex.

        :param ring: The closed curve.
        :param size: The number of points.
        :returns: The points, shape ``(size, 2)``.
        """
        arc = ring.length * np.arange(size) / size
        return shapely.get_coordinates(shapely.line_interpolate_point(ring, arc))
