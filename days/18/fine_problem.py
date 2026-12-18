from dataclasses import dataclass

import numpy as np
import scipy.sparse
import scipy.sparse.linalg
from numpy.typing import NDArray

from multiscale_mesh import MultiscaleMesh


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class FineProblem:
    """
    The fine P1 finite element problem ``-∇·(a ∇u) = f`` with ``u = 0`` on the boundary.

    The coefficient ``a`` is one value per fine triangle. The class assembles the
    stiffness and mass matrices in plain numpy, over all fine triangles or over the
    triangles of one coarse triangle, and solves the problem by a direct LU
    factorisation. Triangles are right isosceles with legs ``h`` and the element
    matrices follow from the gradients of the three barycentric coordinates.
    """

    mesh: MultiscaleMesh
    """The meshes of the unit square."""

    coefficient: NDArray[np.float64]
    """The coefficient ``a`` on each fine triangle, shape ``(2 * M ** 2,)``."""

    def __post_init__(self) -> None:
        """
        Refuse a coefficient that does not give a symmetric positive definite matrix.

        :raises ValueError: If ``coefficient`` does not have one value per fine
            triangle, or a value is not finite and positive.
        """
        triangles = 2 * self.mesh.fine_cells**2
        if self.coefficient.shape != (triangles,):
            raise ValueError(
                f"coefficient must have shape ({triangles},), got "
                f"{self.coefficient.shape}"
            )
        if not np.all(np.isfinite(self.coefficient) & (self.coefficient > 0.0)):
            raise ValueError(
                "coefficient must be finite and positive on every triangle"
            )

    def stiffness(self) -> scipy.sparse.csr_matrix:
        """
        Return the stiffness matrix ``∫ a ∇φ_q·∇φ_p`` over the whole unit square.

        :returns: The matrix over all fine nodes, boundary included.
        """
        cells = np.arange(2 * self.mesh.fine_cells**2)
        stiffness, _ = self._element_matrices(cells)
        return self._assemble(
            stiffness, self.mesh.triangles[cells], self.mesh.node_count
        )

    def mass(self) -> scipy.sparse.csr_matrix:
        """
        Return the mass matrix ``∫ φ_q φ_p`` over the whole unit square.

        :returns: The matrix over all fine nodes, boundary included.
        """
        cells = np.arange(2 * self.mesh.fine_cells**2)
        _, mass = self._element_matrices(cells)
        return self._assemble(mass, self.mesh.triangles[cells], self.mesh.node_count)

    def local(
        self, cells: NDArray[np.int64], nodes: NDArray[np.int64]
    ) -> tuple[scipy.sparse.csr_matrix, scipy.sparse.csr_matrix]:
        """
        Return the stiffness and mass matrices of some triangles on their own vertices.

        :param cells: The fine triangles to assemble over.
        :param nodes: The fine nodes of those triangles, in increasing order.
        :returns: The stiffness and the mass matrix, each ``len(nodes)`` square and
            indexed by the position in ``nodes``.
        """
        stiffness, mass = self._element_matrices(cells)
        corners = np.searchsorted(nodes, self.mesh.triangles[cells])
        return (
            self._assemble(stiffness, corners, nodes.size),
            self._assemble(mass, corners, nodes.size),
        )

    def solve(self, load: NDArray[np.float64]) -> NDArray[np.float64]:
        """
        Solve the problem for the fine P1 source with the given values at the nodes.

        The right-hand side is ``M f``, the exact integral of the product of two P1
        functions, and the equations of the boundary nodes are eliminated.

        :param load: The values of ``f`` at the fine nodes.
        :returns: The nodal values of ``u``, 0 on the boundary.
        :raises ValueError: If ``load`` does not have one value per fine node.
        """
        if load.shape != (self.mesh.node_count,):
            raise ValueError(
                f"load must have shape ({self.mesh.node_count},), got {load.shape}"
            )

        free = ~self.mesh.boundary_nodes
        matrix = self.stiffness()[free][:, free].tocsc()
        right_hand_side = (self.mass() @ load)[free]
        solution = np.zeros(self.mesh.node_count)
        solution[free] = scipy.sparse.linalg.splu(matrix).solve(right_hand_side)
        return solution

    def energy_norm(self, vector: NDArray[np.float64]) -> float:
        """
        Return ``sqrt(∫ a |∇v|²)`` of the P1 function with the given nodal values.

        :param vector: The values at the fine nodes.
        :returns: The norm.
        """
        return float(np.sqrt(vector @ (self.stiffness() @ vector)))

    def _element_matrices(
        self, cells: NDArray[np.int64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """
        Return the element stiffness and mass matrices of some fine triangles.

        With ``∇λ_i = (y_j - y_k, x_k - x_j) / (2 |T|)`` for ``(i, j, k)`` a cyclic
        order of the corners, the stiffness is ``a |T| ∇λ_i·∇λ_j`` and the mass is
        ``|T| (1 + δ_ij) / 12``.

        :param cells: The fine triangles.
        :returns: The two arrays, each of shape ``(len(cells), 3, 3)``.
        """
        corners = self.mesh.coordinates[self.mesh.triangles[cells]]
        x, y = corners[:, :, 0], corners[:, :, 1]
        next_, after = [1, 2, 0], [2, 0, 1]
        double_area = (x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (
            x[:, 2] - x[:, 0]
        ) * (y[:, 1] - y[:, 0])
        area = 0.5 * np.abs(double_area)
        gradients = (
            np.stack([y[:, next_] - y[:, after], x[:, after] - x[:, next_]], axis=2)
            / (double_area[:, None, None])
        )
        stiffness = (
            self.coefficient[cells, None, None]
            * area[:, None, None]
            * np.einsum("cid,cjd->cij", gradients, gradients)
        )
        mass = area[:, None, None] * (1.0 + np.eye(3)) / 12.0
        return stiffness, mass

    @staticmethod
    def _assemble(
        blocks: NDArray[np.float64], corners: NDArray[np.int64], size: int
    ) -> scipy.sparse.csr_matrix:
        """
        Sum element matrices into a sparse matrix.

        :param blocks: The element matrices, shape ``(c, 3, 3)``.
        :param corners: The indices of the three corners of each element, shape
            ``(c, 3)``.
        :param size: The number of rows and columns.
        :returns: The sparse matrix.
        """
        rows = np.repeat(corners, 3, axis=1)
        columns = np.tile(corners, (1, 3))
        return scipy.sparse.coo_matrix(
            (blocks.reshape(-1), (rows.reshape(-1), columns.reshape(-1))),
            shape=(size, size),
        ).tocsr()
