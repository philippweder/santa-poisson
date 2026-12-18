from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class MultiscaleMesh:
    """
    A coarse and a fine triangle mesh of the unit square, nested.

    The coarse mesh is ``coarse_cells`` by ``coarse_cells`` squares, each split into a
    lower and an upper triangle by the diagonal from its lower-left to its upper-right
    corner. The fine mesh splits every coarse square into ``refinement`` by
    ``refinement`` squares and each of those along the same diagonal, so the diagonal
    of a coarse square is a union of fine diagonals and every coarse edge is a union of
    fine edges. A coarse triangle is therefore a union of ``refinement ** 2`` fine
    triangles.

    A node ``(ix, iy)`` of the fine mesh has the index ``iy * (M + 1) + ix`` with
    ``M = coarse_cells * refinement``, and a coarse vertex ``(i, j)`` has the index
    ``j * (coarse_cells + 1) + i``. Fine square number ``q = jy * M + jx`` holds the
    fine triangles ``2 q`` (lower-left, lower-right, upper-right corner) and ``2 q + 1``
    (lower-left, upper-right, upper-left corner), and coarse triangles are numbered
    alike. The corners of every triangle are listed in the order given here.
    """

    coarse_cells: int
    """The number of coarse squares along a side, ``N``."""

    refinement: int
    """The number of fine squares along a side of a coarse square, ``r``."""

    @dataclass(frozen=True, slots=True, kw_only=True, eq=False)
    class Patch:
        """The part of the fine mesh inside one coarse triangle."""

        nodes: NDArray[np.int64]
        """The fine nodes of the triangle, boundary included, in increasing order."""

        cells: NDArray[np.int64]
        """The fine triangles of the triangle, ``refinement ** 2`` of them."""

        hats: NDArray[np.float64]
        """
        The hat functions of the three corners at ``nodes``, shape ``(n, 3)``.

        Column ``l`` is corner ``l``; a value is an integer over ``refinement``.
        """

        boundary: NDArray[np.bool_]
        """Whether a node of ``nodes`` lies on an edge of the coarse triangle."""

    def __post_init__(self) -> None:
        """
        Refuse a mesh without squares.

        :raises ValueError: If ``coarse_cells`` or ``refinement`` is below 1.
        """
        if self.coarse_cells < 1:
            raise ValueError(
                f"coarse_cells must be at least 1, got {self.coarse_cells}"
            )
        if self.refinement < 1:
            raise ValueError(f"refinement must be at least 1, got {self.refinement}")

    @property
    def fine_cells(self) -> int:
        """The number of fine squares along a side of the unit square, ``M``."""
        return self.coarse_cells * self.refinement

    @property
    def node_count(self) -> int:
        """The number of fine nodes."""
        return (self.fine_cells + 1) ** 2

    @property
    def coarse_node_count(self) -> int:
        """The number of coarse vertices."""
        return (self.coarse_cells + 1) ** 2

    @property
    def coordinates(self) -> NDArray[np.float64]:
        """The positions of the fine nodes, shape ``(node_count, 2)``."""
        side = self.fine_cells
        iy, ix = np.divmod(np.arange(self.node_count), side + 1)
        return np.stack([ix, iy], axis=1) / side

    @property
    def coarse_coordinates(self) -> NDArray[np.float64]:
        """The positions of the coarse vertices, shape ``(coarse_node_count, 2)``."""
        side = self.coarse_cells
        j, i = np.divmod(np.arange(self.coarse_node_count), side + 1)
        return np.stack([i, j], axis=1) / side

    @property
    def triangles(self) -> NDArray[np.int64]:
        """The corners of the fine triangles, shape ``(2 * M ** 2, 3)``."""
        return self._split_squares(self.fine_cells)

    @property
    def coarse_triangles(self) -> NDArray[np.int64]:
        """The corners of the coarse triangles, shape ``(2 * N ** 2, 3)``."""
        return self._split_squares(self.coarse_cells)

    @property
    def centroids(self) -> NDArray[np.float64]:
        """The centroids of the fine triangles, shape ``(2 * M ** 2, 2)``."""
        return self.coordinates[self.triangles].mean(axis=1)

    @property
    def boundary_nodes(self) -> NDArray[np.bool_]:
        """Whether a fine node lies on the boundary of the unit square."""
        side = self.fine_cells
        iy, ix = np.divmod(np.arange(self.node_count), side + 1)
        return (ix % side == 0) | (iy % side == 0)

    @property
    def coarse_boundary_nodes(self) -> NDArray[np.bool_]:
        """Whether a coarse vertex lies on the boundary of the unit square."""
        side = self.coarse_cells
        j, i = np.divmod(np.arange(self.coarse_node_count), side + 1)
        return (i % side == 0) | (j % side == 0)

    @property
    def coarse_edge_nodes(self) -> NDArray[np.bool_]:
        """
        Whether a fine node lies on an edge of a coarse triangle.

        A node ``(ix, iy)`` is at ``(a, b) = (ix, iy) mod r`` in its coarse square. It
        is on a coarse edge when ``a`` or ``b`` is 0, which are the sides of the
        square, or when ``a = b``, which is the diagonal.
        """
        side = self.fine_cells
        iy, ix = np.divmod(np.arange(self.node_count), side + 1)
        a, b = ix % self.refinement, iy % self.refinement
        return (a == 0) | (b == 0) | (a == b)

    def patch(self, index: int) -> Patch:
        """
        Return the fine nodes and triangles inside a coarse triangle.

        In the coarse square, with fine coordinates ``a`` and ``b`` from 0 to ``r``, the
        lower triangle is ``a >= b`` and has the corners ``(0, 0)``, ``(r, 0)`` and
        ``(r, r)``, with the hat values ``(r - a, a - b, b) / r``. The upper triangle is
        ``b >= a`` with the corners ``(0, 0)``, ``(r, r)`` and ``(0, r)``, and the hat
        values ``(r - b, a, b - a) / r``. A fine square with ``a > b`` below the
        diagonal has both its triangles in the lower coarse triangle, one on the
        diagonal has its lower triangle there, and the mirror holds for the upper one.

        :param index: The number of the coarse triangle.
        :returns: The nodes, triangles and hat values of the coarse triangle.
        :raises ValueError: If ``index`` is not the number of a coarse triangle.
        """
        count = 2 * self.coarse_cells**2
        if not 0 <= index < count:
            raise ValueError(f"index must be in [0, {count}), got {index}")

        side, ratio = self.fine_cells, self.refinement
        square, upper = divmod(index, 2)
        j, i = divmod(square, self.coarse_cells)

        a, b = np.meshgrid(np.arange(ratio + 1), np.arange(ratio + 1), indexing="ij")
        inside = (b >= a) if upper else (a >= b)
        a, b = a[inside], b[inside]
        nodes = (j * ratio + b) * (side + 1) + (i * ratio + a)
        if upper:
            numerators = np.stack([ratio - b, a, b - a], axis=1)
        else:
            numerators = np.stack([ratio - a, a - b, b], axis=1)
        order = np.argsort(nodes)

        a, b = np.meshgrid(np.arange(ratio), np.arange(ratio), indexing="ij")
        squares = (j * ratio + b) * side + (i * ratio + a)
        if upper:
            cells = np.concatenate([2 * squares[a <= b] + 1, 2 * squares[a < b]])
        else:
            cells = np.concatenate([2 * squares[a >= b], 2 * squares[a > b] + 1])

        return self.Patch(
            nodes=nodes[order].astype(np.int64),
            cells=np.sort(cells).astype(np.int64),
            hats=numerators[order] / ratio,
            boundary=(numerators[order] == 0).any(axis=1),
        )

    @staticmethod
    def _split_squares(side: int) -> NDArray[np.int64]:
        """
        Return the two triangles of each square of a grid of ``side`` by ``side``.

        :param side: The number of squares along a side.
        :returns: The corners, shape ``(2 * side ** 2, 3)``, in the order of the class.
        """
        row, column = np.divmod(np.arange(side * side), side)
        lower_left = row * (side + 1) + column
        lower_right = lower_left + 1
        upper_left = lower_left + (side + 1)
        upper_right = upper_left + 1

        triangles = np.empty((2 * side * side, 3), dtype=np.int64)
        triangles[0::2] = np.stack([lower_left, lower_right, upper_right], axis=1)
        triangles[1::2] = np.stack([lower_left, upper_right, upper_left], axis=1)
        return triangles
