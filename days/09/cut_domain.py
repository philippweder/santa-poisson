import itertools
import math
from dataclasses import dataclass
from typing import ClassVar, Self

import cutfemx
import dolfinx.fem
import dolfinx.mesh
import numpy as np
import ufl
from cutfemx.cut import CutData, RuntimeQuadratureRules
from mpi4py import MPI

from advent.shapes.shape import Shape


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
# housestyle: ignore[dataclass-unvalidated] ``build`` makes every field
class CutDomain:
    """
    A region cut out of a uniform triangulated square, the background mesh.

    The level set is the signed distance of the region, negative inside, interpolated
    into P1 on the background mesh. The discrete domain is where that P1 function is
    negative, a polygon whose corners lie on the edges of the background cells. A cell
    is cut when the function takes both signs on it, and the cells are then cut along
    the zero contour by CutFEMx. The three measures integrate over the discrete
    domain, over its boundary and over the facets of the ghost penalty.
    """

    SIDE_FRACTION: ClassVar[float] = 0.25
    """
    The largest background cell size, in shortest sides of the region.

    A heuristic: the straight zero contour of a P1 function flattens a boundary feature
    that spans few cells. At this fraction a shortest side spans four cells.
    """

    PAD_CELLS: ClassVar[int] = 2
    """
    The cells of background mesh between the region and the edge of the square.

    Enough to keep every active cell off the edge of the square, by the argument in
    the docstring of ``build``, which is sufficient and not tight.
    """

    NODE_TOLERANCE: ClassVar[float] = 1.0e4 * float(np.finfo(np.float64).eps)
    """
    The distance to the boundary, in extents, under which a node is on the boundary.

    A heuristic: the signed distance has a rounding error of a few ``ε`` times the
    extent, and this is 10 000 ``ε``. See ``build`` for why such a node is refused.
    """

    QUADRATURE_ORDER: ClassVar[int] = 2
    """
    The degree of the runtime quadrature rules of the cut cells.

    A cut cell is cut into straight pieces, as the level set is linear on it, and the
    integrands are products of two P1 functions at most, so degree 2 is exact.
    """

    space: dolfinx.fem.FunctionSpace
    """The P1 Lagrange space on the background mesh."""

    level_set: dolfinx.fem.Function
    """The signed distance of the region, interpolated into ``space``."""

    cut_data: CutData
    """The cut of the background mesh along the zero contour of ``level_set``."""

    domain_rules: RuntimeQuadratureRules
    """The quadrature rules of the part of each cut cell inside the discrete domain."""

    boundary_rules: RuntimeQuadratureRules
    """The quadrature rules of the zero contour of ``level_set``."""

    domain_measure: ufl.Measure
    """Integrates over the discrete domain: the inside cells and the cut parts."""

    boundary_measure: ufl.Measure
    """Integrates over the zero contour, the boundary of the discrete domain."""

    ghost_measure: ufl.Measure
    """Integrates over the interior facets of the ghost penalty."""

    @property
    def mesh(self) -> dolfinx.mesh.Mesh:
        """The background mesh."""
        return self.space.mesh

    @classmethod
    def largest_size(cls, shape: Shape) -> float:
        """
        Return the largest background cell size that keeps the sides of a region.

        :param shape: The planar region.
        :returns: ``SIDE_FRACTION`` of the length of the shortest side of its outer
            boundary.
        """
        shortest = min(
            math.dist(start, end)
            for start, end in itertools.pairwise(shape.polygon.exterior.coords)
        )
        return cls.SIDE_FRACTION * shortest

    @classmethod
    def build(cls, shape: Shape, *, cell_size: float) -> Self:
        """
        Cut a planar region out of a square background mesh of a given cell size.

        The square is centred on the bounding box of the region and made of squares
        with sides ``cell_size``, each split into two triangles. It reaches at least
        ``PAD_CELLS`` cells beyond the bounding box on every side.

        No active cell, one the discrete domain meets, touches the edge of the square,
        so the boundary of the discrete domain is the zero contour alone. A cell is cut
        only if the level set takes both signs on it, and the segment between a vertex
        inside and a vertex outside crosses the boundary of the region: a cut cell holds
        a point of that boundary. A cell inside holds a point of the region. So an
        active cell has a point in the bounding box, and its diameter,
        ``sqrt(2) * cell_size``, is below the ``PAD_CELLS * cell_size`` of padding.

        The level set may not vanish at a node. A boundary of the region that runs along
        the grid lines puts nodes on it up to rounding, with signs that rounding
        decides, and the discrete domain then has a piece of its boundary on the edge
        of a cell. Observed, not argued: the exactness check of ``CutCheck`` fails
        then, with the nodes of a whole edge of the snowflake on the boundary.

        :param shape: The region, in the plane.
        :param cell_size: The side of a square, at most ``largest_size(shape)``
            for the level set to keep the sides of the region.
        :returns: The cut domain, serial.
        :raises ValueError: If the level set is within ``NODE_TOLERANCE`` extents of
            zero at a node.
        """
        min_x, min_y, max_x, max_y = shape.bounds
        extent = max(max_x - min_x, max_y - min_y)
        cells = math.ceil(extent / cell_size) + 2 * cls.PAD_CELLS
        half = 0.5 * cells * cell_size
        centre_x, centre_y = 0.5 * (min_x + max_x), 0.5 * (min_y + max_y)
        mesh = dolfinx.mesh.create_rectangle(
            MPI.COMM_SELF,
            [(centre_x - half, centre_y - half), (centre_x + half, centre_y + half)],
            [cells, cells],
            dolfinx.mesh.CellType.triangle,
        )
        space = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))
        level_set = dolfinx.fem.Function(space, name="phi")
        level_set.interpolate(lambda x: shape.signed_distance(x[: Shape.GDIM]))
        on_boundary = int(
            np.count_nonzero(np.abs(level_set.x.array) <= cls.NODE_TOLERANCE * extent)
        )
        if on_boundary > 0:
            raise ValueError(
                f"{on_boundary} background nodes lie on the boundary of the region to "
                f"rounding with cell_size={cell_size}; choose another size"
            )

        cut_data = cutfemx.cut(level_set)
        order = cls.QUADRATURE_ORDER
        domain_rules = cutfemx.runtime_quadrature(
            cut_data, "phi<0", order
        ).with_physical_points()
        boundary_rules = cutfemx.runtime_quadrature(cut_data, "phi=0", order)
        return cls(
            space=space,
            level_set=level_set,
            cut_data=cut_data,
            domain_rules=domain_rules,
            boundary_rules=boundary_rules,
            domain_measure=ufl.Measure(
                "dx",
                domain=mesh,
                subdomain_id=0,
                subdomain_data=[
                    cutfemx.locate_entities(cut_data, "phi<0"),
                    domain_rules,
                ],
            ),
            boundary_measure=ufl.Measure(
                "dx", domain=mesh, subdomain_id=1, subdomain_data=boundary_rules
            ),
            ghost_measure=ufl.Measure(
                "dS",
                domain=mesh,
                subdomain_id=2,
                subdomain_data=cutfemx.ghost_penalty_facets(cut_data, "phi<0"),
            ),
        )
