import math
from dataclasses import dataclass
from typing import ClassVar

import gmsh
import numpy as np

from advent.solids.surface_mesh import SurfaceMesh


@dataclass(frozen=True, slots=True, kw_only=True)
class TreeSolid:
    """
    A Christmas tree as one closed solid: a trunk and stacked truncated cones, fused.

    The axis is vertical, the base is at height 0 and the top at height ``HEIGHT``.
    The trunk stands on the ground and the cones stand on it and on each other, each
    of the same height. The base of a cone is wider than the top of the one below, so
    the base of each cone ends in a rim that overhangs: the branch tips. The parts
    are fused by OpenCASCADE into one volume, so the faces where they touch are not
    in the surface.

    ``advent.solids.tree.Tree`` is not reused: its surface is the boundary of a
    tetrahedron mesh, which would hide a cone that failed to fuse, and the day may
    not change ``advent``. The two use the same parameter names, with other defaults,
    and the same cone loop.
    """

    HEIGHT: ClassVar[float] = 1.0
    """The height of the tree, from the base of the trunk to the top of the cones."""

    cone_count: int = 4
    """The number of stacked cones, at least 1."""

    cone_radius: float = 0.32
    """The radius of the base of the lowest cone."""

    cone_shrink: float = 0.75
    """The radius of the base of each cone over that of the cone below, in (0, 1]."""

    cone_taper: float = 0.5
    """
    The radius of the top of each cone over that of its base, in (0, 1).
    Not 1, since gmsh refuses a cone of two equal radii.
    """

    trunk_radius: float = 0.06
    """The radius of the trunk, below ``cone_radius``."""

    trunk_height: float = 0.12
    """The height of the trunk, which the lowest cone stands on."""

    @dataclass(frozen=True, slots=True, kw_only=True)
    class Mesh:
        """The surface mesh of the tree and the volume of the solid it bounds."""

        surface: SurfaceMesh
        """The triangles of the surface; one gmsh surface after the other."""

        volume: float
        """The volume of the exact fused solid, as OpenCASCADE reports it."""

    def __post_init__(self) -> None:
        """
        Refuse parameters that do not make one tree.

        :raises ValueError: If ``cone_count`` is not an integer of at least 1, a length
            is not finite and positive, ``cone_shrink`` is not in (0, 1],
            ``cone_taper`` is not in (0, 1), the trunk is not narrower than the
            lowest cone, or the trunk is not lower than the tree.
        """
        # The annotation says int, but a call can pass a float: range() then fails
        # later, and NaN and infinity pass an order test.
        if type(self.cone_count) is not int or self.cone_count < 1:
            raise ValueError(
                f"cone_count must be an integer of at least 1, got {self.cone_count}"
            )
        lengths = (
            ("cone_radius", self.cone_radius),
            ("trunk_radius", self.trunk_radius),
            ("trunk_height", self.trunk_height),
        )
        for name, value in lengths:
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(f"{name} must be finite and positive, got {value}")
        if not 0.0 < self.cone_shrink <= 1.0:
            raise ValueError(f"cone_shrink must be in (0, 1], got {self.cone_shrink}")
        if not 0.0 < self.cone_taper < 1.0:
            raise ValueError(
                f"cone_taper must be in (0, 1), got {self.cone_taper}; gmsh refuses a "
                "cone of two equal radii"
            )
        if not self.trunk_radius < self.cone_radius:
            raise ValueError(
                f"trunk_radius must be below cone_radius, got {self.trunk_radius} "
                f"and {self.cone_radius}"
            )
        if not self.trunk_height < self.HEIGHT:
            raise ValueError(
                f"trunk_height must be below {self.HEIGHT}, got {self.trunk_height}"
            )

    @property
    def cone_height(self) -> float:
        """The height of each cone: what the trunk leaves, shared."""
        return (self.HEIGHT - self.trunk_height) / self.cone_count

    def mesh(self, *, size: float) -> Mesh:
        """
        Return the surface mesh of the tree, made by gmsh.

        Gmsh is initialised without its configuration files and finalised again, so
        it must not be in use by the caller. The triangles of every surface of the
        model are taken as gmsh orders them. Gmsh was observed to orient the triangles
        of an OCC face outward for a solid made as here; this is not assumed, since
        the check of ``GeometryCheck`` tests it. The surfaces come from ``getEntities``
        and not from the boundary of the volumes, which would drop a face that two
        volumes share: a cone that failed to fuse would then leave no trace in the
        mesh. The points of the mesh are the nodes that the triangles use, so a
        surface vertex is one point however many surfaces meet there.

        The surface is read as triangles only, which holds because recombination into
        quadrilaterals is off in gmsh by default and no configuration file is read. A
        failure of gmsh is raised as the exception of gmsh.

        :param size: The cap on the target edge length of the triangles, in the
            units of the height of the tree. Gmsh does not enforce it on the edges.
        :returns: The mesh and the volume of the solid.
        :raises ValueError: If ``size`` is not finite and positive.
        """
        if not (math.isfinite(size) and size > 0.0):
            raise ValueError(f"size must be finite and positive, got {size}")

        gmsh.initialize(readConfigFiles=False)
        try:
            gmsh.option.setNumber("General.Terminal", 0.0)
            gmsh.option.setNumber("Mesh.MeshSizeMax", size)
            self._add_parts()
            occ = gmsh.model.occ
            volume = sum(occ.getMass(3, tag) for _, tag in gmsh.model.getEntities(3))
            gmsh.model.mesh.generate(2)
            tags, coordinates, _ = gmsh.model.mesh.getNodes()
            corners = [
                gmsh.model.mesh.getElements(2, tag)[2][0].reshape(-1, 3)
                for _, tag in gmsh.model.getEntities(2)
            ]
        finally:
            gmsh.finalize()

        corner_tags = np.concatenate(corners)
        used, inverse = np.unique(corner_tags, return_inverse=True)
        order = np.argsort(tags)
        points = coordinates.reshape(-1, 3)[order][np.searchsorted(tags[order], used)]
        surface = SurfaceMesh(
            points=points.T, triangles=inverse.reshape(-1, 3).astype(np.int64)
        )
        return self.Mesh(surface=surface, volume=float(volume))

    def _add_parts(self) -> None:
        """Add the trunk and the cones to the current gmsh model, fused into one."""
        occ = gmsh.model.occ
        trunk = occ.addCylinder(
            0.0, 0.0, 0.0, 0.0, 0.0, self.trunk_height, self.trunk_radius
        )
        cones = []
        for level in range(self.cone_count):
            radius = self.cone_radius * self.cone_shrink**level
            cones.append(
                occ.addCone(
                    0.0,
                    0.0,
                    self.trunk_height + level * self.cone_height,
                    0.0,
                    0.0,
                    self.cone_height,
                    radius,
                    self.cone_taper * radius,
                )
            )
        occ.fuse([(3, trunk)], [(3, tag) for tag in cones])
        occ.synchronize()
