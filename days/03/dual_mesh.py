from dataclasses import dataclass
from typing import ClassVar, Self

import numpy as np
from numpy.typing import NDArray

from advent.shapes.triangle_mesh import TriangleMesh


@dataclass(frozen=True, slots=True, kw_only=True)
class DualMesh:
    """
    The circumcentric dual of a Delaunay triangle mesh, face by face.

    Each vertex owns the control volume bounded by the dual faces of the edges it
    ends. The dual face of an interior edge joins the circumcentres of the two
    triangles that share the edge, and is not clipped to the region. On a Delaunay
    mesh the face is perpendicular to its edge, and its length over the length of
    the edge is half the sum of the two cotangents opposite the edge, the stiffness
    weight of linear finite elements. A mesh that is not Delaunay is not detected
    here. The face length is unsigned, so on such an edge the weight of the scheme
    has the sign opposite to the cotangent weight, and the linear exactness check of
    the day finds it.
    """

    TRIANGLES_PER_INTERIOR_EDGE: ClassVar[int] = 2
    """The number of triangles that share an interior edge."""

    mesh: TriangleMesh
    """The triangle mesh, Delaunay."""

    edges: NDArray[np.int64]
    """The vertex indices of each interior edge, shape ``(k, 2)``, ascending."""

    face_lengths: NDArray[np.float64]
    """The length of the unclipped dual face of each interior edge, shape ``(k,)``."""

    edge_lengths: NDArray[np.float64]
    """The length of each interior edge, shape ``(k,)``."""

    on_boundary: NDArray[np.bool_]
    """Whether each vertex lies on the boundary, shape ``(n,)``."""

    def __post_init__(self) -> None:
        """
        Check that the arrays agree in length with the mesh.

        :raises ValueError: If an array does not have the shape that its field says.
        """
        count = self.mesh.points.shape[1]
        k = self.edges.shape[0]
        if self.edges.shape != (k, TriangleMesh.EDGE_VERTICES):
            raise ValueError(f"edges must have shape (k, 2), got {self.edges.shape}")
        if self.face_lengths.shape != (k,) or self.edge_lengths.shape != (k,):
            raise ValueError(
                f"face_lengths and edge_lengths must have shape ({k},), got "
                f"{self.face_lengths.shape} and {self.edge_lengths.shape}"
            )
        if self.on_boundary.shape != (count,):
            raise ValueError(
                f"on_boundary must have shape ({count},), got {self.on_boundary.shape}"
            )

    @classmethod
    def from_mesh(cls, mesh: TriangleMesh) -> Self:
        """
        Return the dual of a triangulation.

        :param mesh: The triangle mesh. It must be Delaunay for the faces to bound
            the Voronoi cells of the vertices; this is not checked here.
        :returns: The dual: the interior edges and the lengths of their faces.
        :raises ValueError: If an edge belongs to more than two triangles.
        """
        points = mesh.points.T
        triangles = mesh.triangles
        centres = cls._circumcentres(points, triangles)

        directed = np.concatenate(
            [triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]
        )
        owner = np.tile(np.arange(triangles.shape[0]), 3)
        edges, inverse, counts = np.unique(
            np.sort(directed, axis=1), axis=0, return_inverse=True, return_counts=True
        )
        if counts.max() > cls.TRIANGLES_PER_INTERIOR_EDGE:
            raise ValueError(
                f"an edge belongs to {counts.max()} triangles, at most 2 are allowed"
            )

        # The sorted positions of one edge are consecutive, so its first position is
        # the number of positions of all edges before it.
        by_edge = np.argsort(inverse.ravel(), kind="stable")
        first = (np.cumsum(counts) - counts)[counts == cls.TRIANGLES_PER_INTERIOR_EDGE]
        left, right = owner[by_edge[first]], owner[by_edge[first + 1]]
        interior = edges[counts == cls.TRIANGLES_PER_INTERIOR_EDGE]

        return cls(
            mesh=mesh,
            edges=interior,
            face_lengths=np.linalg.norm(centres[left] - centres[right], axis=1),
            edge_lengths=np.linalg.norm(
                points[interior[:, 1]] - points[interior[:, 0]], axis=1
            ),
            on_boundary=np.isin(np.arange(points.shape[0]), mesh.boundary_edges),
        )

    @staticmethod
    def _circumcentres(
        points: NDArray[np.float64], triangles: NDArray[np.int64]
    ) -> NDArray[np.float64]:
        """
        Return the circumcentre of each triangle.

        The formula works in the frame of the first corner, which keeps the
        magnitudes of its terms at the size of the triangle.

        :param points: The vertex coordinates, shape ``(n, 2)``.
        :param triangles: The vertex indices of each triangle, shape ``(m, 3)``, with
            positive area.
        :returns: The circumcentres, shape ``(m, 2)``.
        """
        origin = points[triangles[:, 0]]
        first = points[triangles[:, 1]] - origin
        second = points[triangles[:, 2]] - origin
        first_sq = np.sum(first**2, axis=1)
        second_sq = np.sum(second**2, axis=1)
        twice_cross = 2.0 * (first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0])
        return origin + np.column_stack(
            [
                (second[:, 1] * first_sq - first[:, 1] * second_sq) / twice_cross,
                (first[:, 0] * second_sq - second[:, 0] * first_sq) / twice_cross,
            ]
        )
