from dataclasses import dataclass
from typing import Self

import numpy as np
import scipy.sparse
import scipy.sparse.linalg
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
# housestyle: ignore[dataclass-unvalidated] built by assemble only, from a mesh
class LinearSystem:
    """
    The matrices of linear elements on a mesh, assembled without dolfinx.

    The checks of the day measure the solution against these matrices, which come from
    the closed formulas for a triangle and share no code with the solver.
    """

    stiffness: scipy.sparse.csr_matrix
    """The integrals of the products of the gradients of two hat functions."""

    mass: scipy.sparse.csr_matrix
    """The integrals of the products of two hat functions."""

    interior: NDArray[np.int64]
    """The nodes that are not on the boundary."""

    boundary: NDArray[np.int64]
    """The nodes of the edges that belong to one triangle only."""

    @classmethod
    def assemble(
        cls, *, points: NDArray[np.float64], triangles: NDArray[np.int64]
    ) -> Self:
        """
        Assemble the matrices.

        :param points: The nodes, shape ``(2, n)``.
        :param triangles: The nodes of each triangle, counter-clockwise, ``(m, 3)``.
        :returns: The system.
        """
        corners = points[:, triangles]
        edges = np.roll(corners, 1, axis=2) - np.roll(corners, -1, axis=2)
        areas = 0.5 * (
            edges[0, :, 2] * edges[1, :, 0] - edges[1, :, 2] * edges[0, :, 0]
        )
        stiffness = np.einsum("dki,dkj->kij", edges, edges) / (4 * areas[:, None, None])
        mass = areas[:, None, None] / 12.0 * (np.ones((3, 3)) + np.eye(3))

        rows = np.repeat(triangles, 3, axis=1).ravel()
        columns = np.tile(triangles, (1, 3)).ravel()
        shape = (points.shape[1], points.shape[1])

        sides = np.sort(
            np.concatenate([triangles[:, [i, (i + 1) % 3]] for i in range(3)]), axis=1
        )
        unique, counts = np.unique(sides, axis=0, return_counts=True)
        boundary = np.unique(unique[counts == 1])
        return cls(
            stiffness=scipy.sparse.csr_matrix(
                (stiffness.ravel(), (rows, columns)), shape=shape
            ),
            mass=scipy.sparse.csr_matrix((mass.ravel(), (rows, columns)), shape=shape),
            interior=np.setdiff1d(np.arange(points.shape[1]), boundary),
            boundary=boundary,
        )

    @property
    def stiffness_norm(self) -> float:
        """The largest row sum of ``|K|``, which bounds the 2-norm of ``K``."""
        return float(scipy.sparse.linalg.norm(self.stiffness, np.inf))

    def smallest_eigenvalue(self) -> float:
        """
        Compute the smallest eigenvalue of the stiffness matrix of the interior nodes.

        :returns: The eigenvalue, by Lanczos iteration on the inverse.
        """
        inner = self.stiffness[self.interior][:, self.interior].tocsc()
        start = np.ones(self.interior.size)
        values = scipy.sparse.linalg.eigsh(
            inner, k=1, sigma=0.0, v0=start, return_eigenvectors=False
        )
        return float(values[0])
