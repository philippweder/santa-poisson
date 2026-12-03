import warnings
from dataclasses import dataclass
from typing import Self

import numpy as np
import scipy.sparse
import scipy.sparse.linalg
from numpy.typing import NDArray

from dual_mesh import DualMesh


@dataclass(frozen=True, slots=True, kw_only=True)
class FiniteVolumeSystem:
    """
    The linear system of a vertex-centred finite volume scheme.

    The equation is ``-div(k grad u) = f``. Every vertex owns one control volume of the
    dual mesh, on which ``k`` and ``f`` are constant. The flux out of the volume of
    vertex ``i`` across the face of the edge to vertex ``j`` is ``w_ij (u_i - u_j)``,
    with ``w_ij`` the harmonic mean of the two values of ``k`` times the length of the
    unclipped face over the length of the edge. A vertex on the boundary carries the
    Dirichlet value and is eliminated: the unknowns are the interior vertices, and the
    system is ``sum_j w_ij (u_i - u_j) = load_i`` for each of them.
    """

    matrix: scipy.sparse.csc_array
    """The matrix of the interior vertices, symmetric, shape ``(q, q)``."""

    rhs: NDArray[np.float64]
    """The right-hand side: the loads, plus the weights times the Dirichlet values."""

    unknowns: NDArray[np.int64]
    """The vertex index of each unknown, ascending, shape ``(q,)``."""

    dirichlet: NDArray[np.float64]
    """The value of ``u`` at each vertex, meaningful at the boundary, shape ``(n,)``."""

    def __post_init__(self) -> None:
        """
        Check that the pieces of the system have the sizes of its unknowns.

        :raises ValueError: If the matrix is not square, or ``rhs`` or ``unknowns``
            does not have as many entries as it has rows.
        """
        q = self.unknowns.size
        if self.matrix.shape != (q, q) or self.rhs.shape != (q,):
            raise ValueError(
                f"for {q} unknowns the matrix must have shape ({q}, {q}) and rhs "
                f"({q},), got {self.matrix.shape} and {self.rhs.shape}"
            )

    @classmethod
    def assemble(
        cls,
        *,
        dual: DualMesh,
        conductivity: NDArray[np.float64],
        load: NDArray[np.float64],
        dirichlet: NDArray[np.float64],
    ) -> Self:
        """
        Assemble the system of a problem on the control volumes of a Delaunay mesh.

        :param dual: The dual mesh.
        :param conductivity: The value of ``k`` on the control volume of each vertex,
            positive, shape ``(n,)``.
        :param load: The integral of ``f`` over the control volume of each vertex,
            shape ``(n,)``.
        :param dirichlet: The boundary value at each vertex, shape ``(n,)``; the
            entries of interior vertices are not used.
        :returns: The system.
        :raises ValueError: If an array does not have shape ``(n,)``, a value of ``k``
            is not positive, or the mesh has no interior vertex.
        """
        count = dual.on_boundary.size
        for name, values in (
            ("conductivity", conductivity),
            ("load", load),
            ("dirichlet", dirichlet),
        ):
            if values.shape != (count,):
                raise ValueError(
                    f"{name} must have shape ({count},), got {values.shape}"
                )
        if not np.all(conductivity > 0.0):
            raise ValueError("conductivity must be positive")

        unknowns = np.flatnonzero(~dual.on_boundary)
        if unknowns.size == 0:
            raise ValueError("the mesh has no interior vertex")
        position = np.full(count, -1, dtype=np.int64)
        position[unknowns] = np.arange(unknowns.size)

        first, second = dual.edges[:, 0], dual.edges[:, 1]
        k_first, k_second = conductivity[first], conductivity[second]
        weight = (
            (2.0 * k_first * k_second / (k_first + k_second))
            * dual.face_lengths
            / dual.edge_lengths
        )

        rows: list[NDArray[np.int64]] = []
        columns: list[NDArray[np.int64]] = []
        entries: list[NDArray[np.float64]] = []
        rhs = load[unknowns].astype(np.float64)
        for here, there in ((first, second), (second, first)):
            owned = position[here] >= 0
            neighbour_unknown = owned & (position[there] >= 0)
            neighbour_fixed = owned & (position[there] < 0)
            # The diagonal gets the weight of every edge of the vertex, and an
            # unknown neighbour couples off the diagonal.
            rows += [position[here[owned]], position[here[neighbour_unknown]]]
            columns += [position[here[owned]], position[there[neighbour_unknown]]]
            entries += [weight[owned], -weight[neighbour_unknown]]
            np.add.at(
                rhs,
                position[here[neighbour_fixed]],
                weight[neighbour_fixed] * dirichlet[there[neighbour_fixed]],
            )

        matrix = scipy.sparse.coo_array(
            (np.concatenate(entries), (np.concatenate(rows), np.concatenate(columns))),
            shape=(unknowns.size, unknowns.size),
        ).tocsc()
        return cls(
            matrix=matrix, rhs=rhs, unknowns=unknowns, dirichlet=dirichlet.copy()
        )

    def solve(self) -> NDArray[np.float64]:
        """
        Solve the system with a sparse direct solver.

        :returns: The value of ``u`` at every vertex: the solution at the interior
            vertices and the Dirichlet value at the boundary vertices, shape ``(n,)``.
        :raises ValueError: If the matrix is singular to the solver.
        """
        with warnings.catch_warnings():
            # The solver signals a singular matrix by a warning and returns NaNs.
            warnings.simplefilter("error", scipy.sparse.linalg.MatrixRankWarning)
            try:
                solution = scipy.sparse.linalg.spsolve(self.matrix, self.rhs)
            except scipy.sparse.linalg.MatrixRankWarning as warning:
                raise ValueError("the matrix is singular") from warning

        values = self.dirichlet.copy()
        values[self.unknowns] = solution
        return values
