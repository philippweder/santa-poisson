from dataclasses import dataclass
from typing import Self

import dolfinx.fem
import dolfinx.mesh
import numpy as np
import scipy.sparse
import ufl
from mpi4py import MPI
from numpy.typing import NDArray

from multiscale_mesh import MultiscaleMesh
from snowflake_field import SnowflakeField


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
# housestyle: ignore[dataclass-unvalidated] assemble builds it from a checked mesh
class DolfinxSystem:
    """
    The fine P1 stiffness and mass matrices, assembled by DOLFINx for the checks.

    The checks need the fine matrices from a route apart from ``FineProblem``: the
    mesh is made by ``dolfinx.mesh.create_unit_square`` with the diagonal from the
    lower left to the upper right, the matrices come from UFL forms, and the
    coefficient is evaluated afresh by the field, not read from the solver's array.
    The field is evaluated at the centroids of ``MultiscaleMesh``, the same numbers
    as the solver's: a centroid within rounding of an outline would be classified
    differently at DOLFINx's own centroids, which differ in the last bit, and no
    tolerance can repair a decision like that. The values are then moved to the
    DOLFINx triangles by their centroids, and rows and columns are put in the node
    order of ``MultiscaleMesh``, which DOLFINx does not keep.
    """

    stiffness: scipy.sparse.csr_matrix
    """The stiffness matrix ``∫ a ∇φ_q·∇φ_p``, in the node order of the mesh class."""

    mass: scipy.sparse.csr_matrix
    """The mass matrix ``∫ φ_q φ_p``, in the node order of the mesh class."""

    lowest: float
    """The lowest value of the coefficient on a triangle."""

    @classmethod
    def assemble(cls, *, mesh: MultiscaleMesh, field: SnowflakeField) -> Self:
        """
        Assemble the matrices on a DOLFINx copy of the fine triangulation.

        The copy is checked against ``mesh``: DOLFINx's nodes must be the fine nodes,
        each once, and the centroids of its triangles must be those of ``mesh``, which
        fails for the other diagonal. Both are compared as integers, in units of a
        third of a fine cell, which a centroid is a multiple of, and the same keys
        pair the triangles.

        :param mesh: The meshes of the unit square.
        :param field: The coefficient.
        :returns: The matrices and the lowest coefficient.
        :raises ValueError: If the DOLFINx triangulation is not the fine one of
            ``mesh``.
        """
        side = mesh.fine_cells
        dolfinx_mesh = dolfinx.mesh.create_unit_square(
            MPI.COMM_WORLD,
            side,
            side,
            dolfinx.mesh.CellType.triangle,
            diagonal=dolfinx.mesh.DiagonalType.right,
        )
        space = dolfinx.fem.functionspace(dolfinx_mesh, ("Lagrange", 1))
        nodes = np.rint(space.tabulate_dof_coordinates()[:, :2] * side).astype(np.int64)
        order = nodes[:, 1] * (side + 1) + nodes[:, 0]
        if not np.array_equal(np.sort(order), np.arange(mesh.node_count)):
            raise ValueError("the DOLFINx nodes are not the nodes of the fine mesh")

        dim = dolfinx_mesh.topology.dim
        cells = np.arange(dolfinx_mesh.topology.index_map(dim).size_local)
        centroids = dolfinx.mesh.compute_midpoints(dolfinx_mesh, dim, cells)[:, :2]
        theirs = cls._keys(np.rint(3 * side * centroids).astype(np.int64))
        ours = cls._keys(np.rint(3 * side * mesh.centroids).astype(np.int64))
        their_order, our_order = np.argsort(theirs), np.argsort(ours)
        if not np.array_equal(theirs[their_order], ours[our_order]):
            raise ValueError("the DOLFINx triangles are not those of the fine mesh")

        coefficient = dolfinx.fem.Function(
            dolfinx.fem.functionspace(dolfinx_mesh, ("DG", 0))
        )
        values = np.empty(cells.size)
        values[their_order] = field.values(mesh.centroids)[our_order]
        coefficient.x.array[coefficient.function_space.dofmap.list[:, 0]] = values

        trial, test = ufl.TrialFunction(space), ufl.TestFunction(space)
        stiffness = dolfinx.fem.assemble_matrix(
            dolfinx.fem.form(
                coefficient * ufl.inner(ufl.grad(trial), ufl.grad(test)) * ufl.dx
            )
        ).to_scipy()
        mass = dolfinx.fem.assemble_matrix(
            dolfinx.fem.form(ufl.inner(trial, test) * ufl.dx)
        ).to_scipy()

        permutation = scipy.sparse.coo_matrix(
            (np.ones(order.size), (order, np.arange(order.size))),
            shape=(order.size, order.size),
        ).tocsr()
        return cls(
            stiffness=(permutation @ stiffness @ permutation.T).tocsr(),
            mass=(permutation @ mass @ permutation.T).tocsr(),
            lowest=float(values.min()),
        )

    @staticmethod
    def _keys(points: NDArray[np.int64]) -> NDArray[np.int64]:
        """
        Return one integer key for each integer position.

        :param points: Integer positions, shape ``(n, 2)``, with coordinates below
            ``2 ** 31``.
        :returns: ``x * 2 ** 32 + y`` of each position, shape ``(n,)``.
        """
        return points[:, 0] * 2**32 + points[:, 1]
