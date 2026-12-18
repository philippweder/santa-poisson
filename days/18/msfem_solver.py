import sys
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import scipy.sparse
import scipy.sparse.linalg
from numpy.typing import NDArray

from fine_problem import FineProblem


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
# housestyle: ignore[dataclass-unvalidated] the problem validates its own mesh and field
class MsfemSolver:
    """
    The multiscale finite element method on a coarse triangle mesh, no oversampling.

    For each coarse triangle ``T`` and corner ``i``, ``solve`` finds the fine P1
    function ``φ_i^T`` that solves ``-∇·(a ∇φ) = 0`` in ``T`` on the fine mesh and
    equals the linear hat function of the corner on the edges of ``T``. The functions of
    all triangles of a vertex glue to the conforming ``φ_i`` of that vertex, for all
    coarse vertices, boundary ones included. The coarse stiffness matrix and the load
    are summed over the coarse triangles, ``K_ij = Σ_T ∫_T a ∇φ_j^T·∇φ_i^T`` and
    ``F_i = Σ_T ∫_T f φ_i^T``, the coarse vertices on the boundary are fixed at 0, and
    the multiscale solution is ``u_H = Σ_j U_j φ_j`` on the fine mesh.

    The coefficient of the fine problem is the one the local problems are solved with.
    The precision is ``float64``; the local problems and the coarse problem are solved
    by LU factorisation, so the rounding of a solve is a backward error.
    """

    EPSILON: ClassVar[float] = sys.float_info.epsilon
    """The machine epsilon of ``float64``, the unit of the rounding terms."""

    BACKWARD_ERROR_FACTOR: ClassVar[float] = 10.0
    """
    The factor ``c`` in the rounding bounds ``c ε`` of every check of the day.

    A heuristic: a round margin for one LU solve and a sum of a few thousand terms,
    with no bound behind it; the worst case ``n ε`` of such a sum is far larger.
    """

    problem: FineProblem
    """The fine problem: the meshes, and the coefficient of the local problems."""

    @dataclass(frozen=True, slots=True, kw_only=True, eq=False)
    class Result:
        """The outcome of one multiscale solve."""

        basis: scipy.sparse.csr_matrix
        """The glued basis functions as columns, shape ``(fine, coarse)`` nodes."""

        stiffness: NDArray[np.float64]
        """The coarse stiffness matrix ``K``, assembled triangle by triangle."""

        load: NDArray[np.float64]
        """The coarse load ``F``, assembled triangle by triangle."""

        coefficients: NDArray[np.float64]
        """The solution ``U`` at the coarse vertices, 0 on the boundary."""

        solution: NDArray[np.float64]
        """The multiscale solution ``u_H = Φ U`` at the fine nodes."""

    def solve(self, *, source: NDArray[np.float64]) -> Result:
        """
        Solve the local problems, assemble the coarse problem and solve it.

        :param source: The values of ``f`` at the fine nodes.
        :returns: The basis, the coarse system, and the solutions.
        :raises ValueError: If ``source`` does not have one value per fine node.
        """
        mesh = self.problem.mesh
        if source.shape != (mesh.node_count,):
            raise ValueError(
                f"source must have shape ({mesh.node_count},), got {source.shape}"
            )

        corners = mesh.coarse_triangles
        stiffness = np.zeros((mesh.coarse_node_count, mesh.coarse_node_count))
        load = np.zeros(mesh.coarse_node_count)
        rows: list[NDArray[np.int64]] = []
        columns: list[NDArray[np.int64]] = []
        values: list[NDArray[np.float64]] = []
        for triangle in range(corners.shape[0]):
            patch = mesh.patch(triangle)
            local_stiffness, local_mass = self.problem.local(patch.cells, patch.nodes)
            functions = self._local_functions(
                local_stiffness, patch.hats, patch.boundary
            )

            vertices = corners[triangle]
            stiffness[np.ix_(vertices, vertices)] += functions.T @ (
                local_stiffness @ functions
            )
            load[vertices] += functions.T @ (local_mass @ source[patch.nodes])
            rows.append(np.repeat(patch.nodes, 3))
            columns.append(np.tile(vertices, patch.nodes.size))
            values.append(functions.reshape(-1))

        basis = self._glue(
            np.concatenate(rows), np.concatenate(columns), np.concatenate(values)
        )
        free = ~mesh.coarse_boundary_nodes
        coefficients = np.zeros(mesh.coarse_node_count)
        coefficients[free] = np.linalg.solve(stiffness[np.ix_(free, free)], load[free])
        return self.Result(
            basis=basis,
            stiffness=stiffness,
            load=load,
            coefficients=coefficients,
            solution=basis @ coefficients,
        )

    @staticmethod
    def _local_functions(
        local_stiffness: scipy.sparse.csr_matrix,
        hats: NDArray[np.float64],
        boundary: NDArray[np.bool_],
    ) -> NDArray[np.float64]:
        """
        Solve the three local problems of one coarse triangle.

        The rows of the interior nodes of the triangle see only the fine triangles
        inside it, so ``A_II φ_I = -A_IB hat_B`` is the discrete form of the local
        equation, with the linear hat function as data on the edges.

        :param local_stiffness: The stiffness matrix of the triangle on its nodes.
        :param hats: The hat functions of the three corners at the nodes.
        :param boundary: Whether a node lies on an edge of the triangle.
        :returns: The local basis functions at the nodes, shape ``(n, 3)``.
        """
        interior = ~boundary
        rows = local_stiffness[interior]
        factors = scipy.sparse.linalg.splu(rows[:, interior].tocsc())
        functions = hats.copy()
        functions[interior] = factors.solve(-(rows[:, boundary] @ hats[boundary]))
        return functions

    def _glue(
        self,
        rows: NDArray[np.int64],
        columns: NDArray[np.int64],
        values: NDArray[np.float64],
    ) -> scipy.sparse.csr_matrix:
        """
        Glue the local functions into one matrix, one entry for each node and vertex.

        A node on a coarse edge lies in two triangles, and a coarse vertex in up to
        six, each giving an entry for a vertex they share. Those entries are all the
        linear hat function at the node, so they are equal, and the first is kept.
        Summing them would count a node twice.

        :param rows: The fine node of each entry.
        :param columns: The coarse vertex of each entry.
        :param values: The value of each entry.
        :returns: The matrix with one basis function for each coarse vertex.
        """
        mesh = self.problem.mesh
        keys = rows * mesh.coarse_node_count + columns
        _, first = np.unique(keys, return_index=True)
        return scipy.sparse.coo_matrix(
            (values[first], (rows[first], columns[first])),
            shape=(mesh.node_count, mesh.coarse_node_count),
        ).tocsr()
