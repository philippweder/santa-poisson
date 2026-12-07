import math
from dataclasses import dataclass
from typing import ClassVar, Self, cast

import dolfinx.io.gmsh
import dolfinx.mesh
import gmsh
import shapely
from mpi4py import MPI

from advent.shapes.candle import Candle
from advent.shapes.shape import Shape


@dataclass(frozen=True, slots=True, kw_only=True)
# housestyle: ignore[dataclass-unvalidated] ``build`` is the one constructor in use and
# validates its argument; the fields are what it makes
class CandleDomain:
    """
    A rectangle around a candle, meshed into flame, wax and air cells.

    The rectangle is ``WIDTH_FACTOR`` times as wide and ``HEIGHT_FACTOR`` times as high
    as the bounding box of ``Candle().build()``, with the same centre. The wax is the
    candle without its flame, and the air is the rest. The three parts are separate
    surfaces of one gmsh model, so a cell lies in exactly one and every polygon edge is
    a mesh edge. Each cell carries the tag of its part.
    """

    WIDTH_FACTOR: ClassVar[float] = 2.0
    """The width of the rectangle, in widths of the candle's bounding box."""

    HEIGHT_FACTOR: ClassVar[float] = 1.5
    """The height of the rectangle, in heights of the candle's bounding box."""

    FLAME_TAG: ClassVar[int] = 1
    """The physical group, and the cell tag, of the flame."""

    WAX_TAG: ClassVar[int] = 2
    """The physical group, and the cell tag, of the wax and the wick below the flame."""

    AIR_TAG: ClassVar[int] = 3
    """The physical group, and the cell tag, of the rectangle outside the candle."""

    MODEL: ClassVar[str] = "advent_candle_domain"
    """The name of the gmsh model the mesh is made in."""

    mesh: dolfinx.mesh.Mesh
    """The triangle mesh of the rectangle."""

    cell_tags: dolfinx.mesh.MeshTags
    """The part of each cell, one of ``FLAME_TAG``, ``WAX_TAG`` and ``AIR_TAG``."""

    candle: Shape
    """The candle with its flame, the outline that is drawn over the solution."""

    flame: Shape
    """The flame alone, whose area the cells tagged ``FLAME_TAG`` must add up to."""

    @classmethod
    def build(cls, *, mesh_size: float) -> Self:
        """
        Mesh the rectangle with the candle and its flame embedded.

        gmsh is initialised for the call and finalised afterwards, also when it raises,
        so gmsh must not be initialised by the caller: its state would be lost.

        :param mesh_size: The target of the largest edge length of the mesh (gmsh's
            ``Mesh.MeshSizeMax``), in the units of the candle, whose height is 1.
        :returns: The domain, its cells tagged.
        :raises ValueError: If ``mesh_size`` is not finite and positive.
        """
        if not (math.isfinite(mesh_size) and mesh_size > 0.0):
            raise ValueError(f"mesh_size must be finite and positive, got {mesh_size}")

        candle = Candle().build()
        flame = Candle().flame()
        wax = Shape.from_geometry(candle.polygon.difference(flame.polygon))
        min_x, min_y, max_x, max_y = candle.bounds
        width = cls.WIDTH_FACTOR * (max_x - min_x)
        height = cls.HEIGHT_FACTOR * (max_y - min_y)

        gmsh.initialize(readConfigFiles=False)
        try:
            gmsh.option.setNumber("General.Terminal", 0.0)
            gmsh.option.setNumber("Mesh.MeshSizeMax", mesh_size)
            gmsh.model.add(cls.MODEL)
            rectangle = gmsh.model.occ.addRectangle(
                0.5 * (min_x + max_x) - 0.5 * width,
                0.5 * (min_y + max_y) - 0.5 * height,
                0.0,
                width,
                height,
            )
            wax_surface = cls._add_surface(wax.polygon)
            flame_surface = cls._add_surface(flame.polygon)
            # The fragment cuts the wax and the flame out of the rectangle and keeps
            # the vertices of the polygons, so the flame cells fill its polygon.
            _, children = gmsh.model.occ.fragment(
                [(Shape.GDIM, rectangle)],
                [(Shape.GDIM, wax_surface), (Shape.GDIM, flame_surface)],
            )
            gmsh.model.occ.synchronize()
            rectangle_parts, wax_parts, flame_parts = (
                {tag for _, tag in part} for part in children
            )
            for group, surfaces in (
                (cls.FLAME_TAG, flame_parts),
                (cls.WAX_TAG, wax_parts),
                (cls.AIR_TAG, rectangle_parts - wax_parts - flame_parts),
            ):
                gmsh.model.addPhysicalGroup(Shape.GDIM, sorted(surfaces), group)
            gmsh.model.mesh.generate(Shape.GDIM)
            data = dolfinx.io.gmsh.model_to_mesh(
                gmsh.model, MPI.COMM_SELF, 0, gdim=Shape.GDIM
            )
        finally:
            gmsh.finalize()

        # model_to_mesh types the tags as optional; they are missing only for a model
        # without physical groups of the cell dimension or a mixed-cell mesh, and this
        # one has three groups and only triangles.
        cell_tags = cast(dolfinx.mesh.MeshTags, data.cell_tags)
        return cls(mesh=data.mesh, cell_tags=cell_tags, candle=candle, flame=flame)

    @staticmethod
    def _add_surface(polygon: shapely.Polygon) -> int:
        """
        Add a closed outline to the current gmsh model as a plane surface.

        :param polygon: The outline; only its exterior ring is used.
        :returns: The tag of the surface.
        """
        points = [
            gmsh.model.occ.addPoint(x, y, 0.0)
            for x, y in shapely.get_coordinates(polygon.exterior)[:-1]
        ]
        lines = [
            gmsh.model.occ.addLine(start, end)
            for start, end in zip(points, points[1:] + points[:1], strict=True)
        ]
        return gmsh.model.occ.addPlaneSurface([gmsh.model.occ.addCurveLoop(lines)])
