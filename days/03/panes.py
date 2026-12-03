from dataclasses import dataclass
from typing import Self

import numpy as np
import shapely
from numpy.typing import NDArray

from advent.shapes.shape import Shape
from advent.shapes.triangle_mesh import TriangleMesh


@dataclass(frozen=True, slots=True, kw_only=True)
class Panes:
    """
    The panes of a window: the Voronoi cell of each mesh vertex, clipped to the region.

    On a Delaunay mesh these are the control volumes of the circumcentric dual. The
    region is convex, so each clipped cell is one convex polygon.
    """

    rings: list[NDArray[np.float64]]
    """The corners of each pane in order, one array of shape ``(c, 2)`` per vertex."""

    areas: NDArray[np.float64]
    """The area of each pane, shape ``(n,)``."""

    def __post_init__(self) -> None:
        """
        Check that there is one area for each pane.

        :raises ValueError: If the number of areas differs from the number of rings.
        """
        if self.areas.shape != (len(self.rings),):
            raise ValueError(
                f"areas must have shape ({len(self.rings)},), got {self.areas.shape}"
            )

    @classmethod
    def from_mesh(cls, mesh: TriangleMesh, *, region: Shape) -> Self:
        """
        Return the panes of the vertices of a triangulation.

        :param mesh: The triangle mesh of ``region``, Delaunay.
        :param region: The convex region that the panes are clipped to.
        :returns: One pane per vertex, in the order of the vertices.
        :raises ValueError: If a vertex does not lie in exactly one Voronoi cell, as
            when two vertices nearly coincide, or if a clipped cell is not one
            polygon, as when the domain is not convex.
        """
        count = mesh.points.shape[1]
        sites = shapely.points(mesh.points.T)
        cells = list(
            shapely.voronoi_polygons(
                shapely.multipoints(sites), extend_to=region.polygon
            ).geoms
        )
        # A site lies strictly inside its own cell, so it meets that cell only.
        site_index, cell_index = shapely.STRtree(cells).query(sites, predicate="within")
        if site_index.size != count:
            raise ValueError(
                f"{count} vertices lie in {site_index.size} Voronoi cells, one each "
                "expected"
            )

        owned = np.empty(count, dtype=object)
        owned[site_index] = [cells[index] for index in cell_index]
        clipped = shapely.intersection(owned, region.polygon)
        kinds = shapely.get_type_id(clipped)
        if np.any(kinds != shapely.GeometryType.POLYGON):
            raise ValueError("a pane is not one polygon; the region must be convex")

        return cls(
            rings=[shapely.get_coordinates(pane)[:-1] for pane in clipped],
            areas=shapely.area(clipped),
        )
