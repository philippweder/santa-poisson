import math
from dataclasses import dataclass
from typing import ClassVar

import gmsh
from dolfinx.io.gmsh import model_to_mesh
from dolfinx.mesh import Mesh
from mpi4py import MPI


@dataclass(frozen=True, slots=True, kw_only=True)
class GlobeMesh:
    """
    The two meshes of day 5, built with gmsh and read into DOLFINx.

    Neither reads the user's gmsh option files, which could change the mesh.
    """

    COMM: ClassVar[MPI.Comm] = MPI.COMM_SELF
    """The communicator of both meshes: the day runs on one process."""

    ROOT: ClassVar[int] = 0
    """The rank that holds the gmsh model, the only rank of ``COMM``."""

    GDIM: ClassVar[int] = 2
    """The number of coordinates of a point: the globe is a plane region."""

    HEXAGON_CORNERS: ClassVar[int] = 6
    """The number of corners of the regular hexagon, which has circumradius 1."""

    size: float
    """The target edge length of the elements, in the units of the unit disc."""

    def __post_init__(self) -> None:
        """
        Refuse a size that is not a positive finite number.

        :raises ValueError: If ``size`` is not finite or not positive.
        """
        if not (math.isfinite(self.size) and self.size > 0.0):
            raise ValueError(f"size must be positive and finite, got {self.size}")

    def disc(self) -> Mesh:
        """
        Return the unit disc, meshed with curved triangles.

        The triangles have second-order geometry: gmsh puts the midpoint of each
        boundary edge on the circle, so the boundary edges are quadratic arcs.

        :returns: The mesh, with geometry of degree 2.
        """
        gmsh.initialize(readConfigFiles=False)
        try:
            self._configure()
            surface = gmsh.model.occ.addDisk(0.0, 0.0, 0.0, 1.0, 1.0)
            return self._read(surface=surface, order=2)
        finally:
            gmsh.finalize()

    def hexagon(self) -> Mesh:
        """
        Return the regular hexagon of circumradius 1, meshed with straight triangles.

        :returns: The mesh, with geometry of degree 1: every element is affine.
        """
        gmsh.initialize(readConfigFiles=False)
        try:
            self._configure()
            corners = [
                gmsh.model.occ.addPoint(
                    math.cos(2.0 * math.pi * k / self.HEXAGON_CORNERS),
                    math.sin(2.0 * math.pi * k / self.HEXAGON_CORNERS),
                    0.0,
                )
                for k in range(self.HEXAGON_CORNERS)
            ]
            sides = [
                gmsh.model.occ.addLine(corners[k], corners[(k + 1) % len(corners)])
                for k in range(len(corners))
            ]
            loop = gmsh.model.occ.addCurveLoop(sides)
            surface = gmsh.model.occ.addPlaneSurface([loop])
            return self._read(surface=surface, order=1)
        finally:
            gmsh.finalize()

    def _configure(self) -> None:
        """
        Start a gmsh model that meshes with elements of the target edge length.

        Both bounds of the length are ``size``, which makes the mesh uniform.
        """
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("Mesh.MeshSizeMin", self.size)
        gmsh.option.setNumber("Mesh.MeshSizeMax", self.size)
        gmsh.model.add("globe")

    def _read(self, *, surface: int, order: int) -> Mesh:
        """
        Mesh the plane region of the open gmsh model and read it into DOLFINx.

        :param surface: The OpenCASCADE tag of the surface.
        :param order: The degree of the geometry of the elements.
        :returns: The mesh.
        """
        gmsh.model.occ.synchronize()
        # The reader takes the cells of the highest dimension in the physical groups.
        gmsh.model.addPhysicalGroup(self.GDIM, [surface])
        gmsh.model.mesh.generate(self.GDIM)
        gmsh.model.mesh.setOrder(order)
        return model_to_mesh(gmsh.model, self.COMM, self.ROOT, gdim=self.GDIM).mesh
