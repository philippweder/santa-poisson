import math
from dataclasses import dataclass
from typing import ClassVar

import gmsh
import numpy as np
import shapely
from numpy.typing import NDArray

from advent.shapes.shape import Shape
from advent.shapes.triangle_mesh import TriangleMesh


@dataclass(frozen=True, slots=True, kw_only=True)
# housestyle: ignore[dataclass-unvalidated] a Shape validates itself
class MetricMesher:
    """
    Mesh a region with triangles whose size and direction follow a metric.

    A metric is a symmetric positive definite matrix ``M`` at each point, and the mesher
    aims at edges ``e`` with ``eᵀ M e = 1``. For ``M = Q diag(1/h_1², 1/h_2²) Qᵀ`` these
    have length ``h_1`` along the first column of ``Q`` and ``h_2`` along the second.

    The original code of Théophile Boinnard calls the remesher mmg here. This class
    gives the same metric to gmsh, whose BAMG algorithm accepts one.
    """

    OPTIONS: ClassVar[tuple[tuple[str, float], ...]] = (
        ("General.Terminal", 0.0),
        ("Mesh.Algorithm", 7.0),
        ("Mesh.MeshSizeFromPoints", 0.0),
        ("Mesh.MeshSizeExtendFromBoundary", 0.0),
        ("Mesh.SmoothRatio", 2.5),
    )
    """
    The gmsh options: BAMG, with sizes from the metric only.

    ``SmoothRatio`` limits how fast the size grows from one edge to the next. Its value
    is a heuristic: gmsh's default spreads the fine triangles of a garland further.
    """

    GMSH_TRIANGLE: ClassVar[int] = 2
    """The element type gmsh gives a three-node triangle."""

    AREA_TOLERANCE: ClassVar[float] = 1e-9
    """
    The largest relative error of the area of a mesh.

    A heuristic, far above the rounding of a sum of areas and far below the area of one
    triangle of the meshes of this day: it tells a full mesh from one with a hole.
    """

    shape: Shape
    """The region, without holes."""

    def mesh(
        self,
        *,
        points: NDArray[np.float64],
        triangles: NDArray[np.int64],
        metric: NDArray[np.float64],
    ) -> TriangleMesh:
        """
        Return a new mesh of the region with the wanted sizes and directions.

        :param points: The nodes of the present mesh, shape ``(2, n)``.
        :param triangles: The nodes of its triangles, shape ``(m, 3)``.
        :param metric: The metric at its nodes, shape ``(n, 2, 2)``.
        :returns: The new mesh.
        :raises ValueError: If ``metric`` is not finite.
        :raises RuntimeError: If the new mesh does not cover the region.
        """
        if not np.all(np.isfinite(metric)):
            raise ValueError("the metric must be finite")

        gmsh.initialize(readConfigFiles=False)
        try:
            for option, value in self.OPTIONS:
                gmsh.option.setNumber(option, value)
            gmsh.model.add("day06")
            self._add_outline()
            self._set_metric(points=points, triangles=triangles, metric=metric)
            gmsh.model.mesh.generate(2)
            tags, coordinates, _ = gmsh.model.mesh.getNodes()
            _, corner_tags = gmsh.model.mesh.getElementsByType(self.GMSH_TRIANGLE)
        finally:
            gmsh.finalize()

        order = np.argsort(tags)
        # unique drops a node that gmsh keeps but no triangle uses.
        used, corners = np.unique(
            np.searchsorted(tags[order], corner_tags), return_inverse=True
        )
        return self._checked(
            points=coordinates.reshape(-1, 3)[order][used, :2].T,
            triangles=corners.reshape(-1, 3),
        )

    def _add_outline(self) -> None:
        """Add the region to the current gmsh model."""
        vertices = shapely.get_coordinates(self.shape.polygon.exterior)[:-1]
        corners = [gmsh.model.geo.addPoint(x, y, 0.0) for x, y in vertices]
        lines = [
            gmsh.model.geo.addLine(start, end)
            for start, end in zip(corners, corners[1:] + corners[:1], strict=True)
        ]
        gmsh.model.geo.addPlaneSurface([gmsh.model.geo.addCurveLoop(lines)])
        gmsh.model.geo.synchronize()

    @staticmethod
    def _set_metric(
        *,
        points: NDArray[np.float64],
        triangles: NDArray[np.int64],
        metric: NDArray[np.float64],
    ) -> None:
        """
        Make ``metric`` the background field of the current gmsh model.

        :param points: The nodes of the present mesh, shape ``(2, n)``.
        :param triangles: The nodes of its triangles, shape ``(m, 3)``.
        :param metric: The metric at its nodes, shape ``(n, 2, 2)``.
        """
        # gmsh wants a 3 by 3 tensor; the entry of the unused third axis is 1.
        tensor = np.zeros((points.shape[1], 3, 3))
        tensor[:, :2, :2] = metric
        tensor[:, 2, 2] = 1.0
        x, y = points[:, triangles]
        count = triangles.shape[0]
        rows = np.hstack([x, y, np.zeros_like(x), tensor[triangles].reshape(count, -1)])
        view = gmsh.view.add("metric")
        gmsh.view.addListData(view, "TT", count, rows.ravel())
        field = gmsh.model.mesh.field.add("PostView")
        gmsh.model.mesh.field.setNumber(field, "ViewTag", view)
        gmsh.model.mesh.field.setAsBackgroundMesh(field)

    def _checked(
        self, *, points: NDArray[np.float64], triangles: NDArray[np.int64]
    ) -> TriangleMesh:
        """
        Turn ``triangles`` counter-clockwise and check that they fill the region.

        :param points: The nodes, shape ``(2, n)``.
        :param triangles: The nodes of the triangles, shape ``(m, 3)``.
        :returns: The mesh.
        :raises RuntimeError: If the areas do not add up to the area of the region.
        """
        corners = points[:, triangles]
        first = corners[:, :, 1] - corners[:, :, 0]
        second = corners[:, :, 2] - corners[:, :, 0]
        areas = 0.5 * (first[0] * second[1] - first[1] * second[0])
        triangles = np.where(areas[:, None] < 0.0, triangles[:, ::-1], triangles)
        wanted = self.shape.polygon.area
        covered = math.fsum(np.abs(areas))
        if not abs(covered - wanted) <= self.AREA_TOLERANCE * wanted:
            raise RuntimeError(
                f"the mesh has area {covered:.12g}, the region {wanted:.12g}"
            )

        edges = np.sort(
            np.concatenate([triangles[:, [i, (i + 1) % 3]] for i in range(3)]), axis=1
        )
        unique, counts = np.unique(edges, axis=0, return_counts=True)
        return TriangleMesh(
            points=points, triangles=triangles, boundary_edges=unique[counts == 1]
        )
