import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import scipy.sparse
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True, kw_only=True)
class Q1Grid:
    """
    A grid of square cells with Q1 elements, assembled here and not by gridlod.

    The checks of the day compare gridlod's output with matrices that gridlod did not
    make, so this class assembles the stiffness and mass matrices of the fine grid on
    its own, from the bilinear shape functions and a 2 by 2 Gauss rule, and builds the
    coarse hat functions on it. Nodes and cells are numbered with ``x`` fastest, the
    convention of gridlod: the node ``(i, j)`` has the index ``j (cells_x + 1) + i``,
    and the cell ``(i, j)`` the index ``j cells_x + i``. The four nodes of a cell are
    ordered ``(0, 0), (1, 0), (0, 1), (1, 1)`` in cell coordinates.
    """

    GAUSS_POINTS: ClassVar[tuple[float, float]] = (
        0.5 * (1.0 - 1.0 / math.sqrt(3.0)),
        0.5 * (1.0 + 1.0 / math.sqrt(3.0)),
    )
    """
    The two Gauss points on ``[0, 1]``, each with the weight ``1/2``.

    The rule is exact up to degree 3 in one variable, and every entry of the local
    mass and stiffness matrices has degree at most 2 in each variable.
    """

    cells_x: int
    """The number of cells along the first axis."""

    cells_y: int
    """The number of cells along the second axis."""

    spacing: float
    """The side of a cell; it enters the mass matrix only."""

    def __post_init__(self) -> None:
        """
        Refuse a grid without cells and a spacing that is not positive and finite.

        :raises ValueError: If ``cells_x`` or ``cells_y`` is below 1, or ``spacing`` is
            not positive and finite.
        """
        if self.cells_x < 1 or self.cells_y < 1:
            raise ValueError(
                f"the grid needs at least one cell along each axis, got "
                f"{self.cells_x} by {self.cells_y}"
            )
        if not 0.0 < self.spacing < math.inf:
            raise ValueError(f"spacing must be positive and finite, got {self.spacing}")

    @property
    def nodes(self) -> int:
        """The number of nodes."""
        return (self.cells_x + 1) * (self.cells_y + 1)

    def stiffness(self, coefficient: NDArray[np.float64]) -> scipy.sparse.csr_matrix:
        """
        Assemble ``∫ a ∇u·∇v`` for ``coefficient`` constant on each cell.

        On a square cell of side ``h`` the shape functions are ``N(x / h)`` for the
        reference ones ``N``, so ``∫ ∇N_a·∇N_b dx`` is ``h^-2 h^2`` times the integral
        on the reference square: ``h`` drops out, and the local matrix is the same
        for every cell.

        :param coefficient: The value on each cell, shape ``(cells_x * cells_y,)``.
        :returns: The symmetric matrix of the nodes.
        :raises ValueError: If ``coefficient`` does not have one value per cell.
        """
        local = np.zeros((4, 4))
        for point_x in self.GAUSS_POINTS:
            for point_y in self.GAUSS_POINTS:
                gradient = self._gradients(point_x, point_y)
                local += 0.25 * gradient @ gradient.T
        return self._assemble(local, coefficient)

    def mass(self) -> scipy.sparse.csr_matrix:
        """
        Assemble ``∫ u v`` with the coefficient 1.

        :returns: The symmetric matrix of the nodes.
        """
        local = np.zeros((4, 4))
        for point_x in self.GAUSS_POINTS:
            for point_y in self.GAUSS_POINTS:
                values = self._values(point_x, point_y)
                local += 0.25 * self.spacing**2 * np.outer(values, values)
        return self._assemble(local, np.ones(self.cells_x * self.cells_y))

    def hats(self, *, coarse_x: int, coarse_y: int) -> scipy.sparse.csr_matrix:
        """
        Return the bilinear hat functions of a coarser grid, as values at the nodes.

        Column ``J (coarse_x + 1) + I`` holds the hat of the coarse node ``(I, J)``:
        the product of two one-dimensional hats. The one-dimensional hat at the fine
        index ``i``, for ``f`` fine cells per coarse cell, has the value
        ``(f - |i - I f|) / f`` where that is positive and 0 elsewhere, computed in
        integers up to one division.

        :param coarse_x: The number of coarse cells along the first axis.
        :param coarse_y: The number of coarse cells along the second axis.
        :returns: The matrix, shape ``(nodes, (coarse_x + 1) * (coarse_y + 1))``.
        :raises ValueError: If a count of coarse cells does not divide the number of
            fine cells along its axis.
        """
        if self.cells_x % coarse_x != 0 or self.cells_y % coarse_y != 0:
            raise ValueError(
                f"{coarse_x} by {coarse_y} coarse cells do not divide the "
                f"{self.cells_x} by {self.cells_y} cells of the grid"
            )
        return scipy.sparse.kron(
            self._hats_1d(self.cells_y, coarse_y),
            self._hats_1d(self.cells_x, coarse_x),
            format="csr",
        )

    @staticmethod
    def _hats_1d(cells: int, coarse: int) -> scipy.sparse.csr_matrix:
        """
        Return the one-dimensional hats of ``coarse`` intervals on ``cells`` intervals.

        :param cells: The number of fine intervals.
        :param coarse: The number of coarse intervals, a divisor of ``cells``.
        :returns: The matrix, shape ``(cells + 1, coarse + 1)``.
        """
        per = cells // coarse
        fine = np.arange(cells + 1)[:, None]
        node = np.arange(coarse + 1)[None, :]
        offset = np.abs(fine - node * per)
        return scipy.sparse.csr_matrix(np.maximum(per - offset, 0) / per)

    @staticmethod
    def _values(point_x: float, point_y: float) -> NDArray[np.float64]:
        """
        Return the four shape functions of the reference square at a point.

        :param point_x: The first coordinate in ``[0, 1]``.
        :param point_y: The second coordinate in ``[0, 1]``.
        :returns: The values, ordered ``(0, 0), (1, 0), (0, 1), (1, 1)``.
        """
        return np.array(
            [
                (1.0 - point_x) * (1.0 - point_y),
                point_x * (1.0 - point_y),
                (1.0 - point_x) * point_y,
                point_x * point_y,
            ]
        )

    @staticmethod
    def _gradients(point_x: float, point_y: float) -> NDArray[np.float64]:
        """
        Return the gradients of the four shape functions of the reference square.

        :param point_x: The first coordinate in ``[0, 1]``.
        :param point_y: The second coordinate in ``[0, 1]``.
        :returns: The gradients, shape ``(4, 2)``, in the order of ``_values``.
        """
        return np.array(
            [
                [-(1.0 - point_y), -(1.0 - point_x)],
                [(1.0 - point_y), -point_x],
                [-point_y, (1.0 - point_x)],
                [point_y, point_x],
            ]
        )

    def _assemble(
        self, local: NDArray[np.float64], coefficient: NDArray[np.float64]
    ) -> scipy.sparse.csr_matrix:
        """
        Sum the ``local`` matrix, weighted by ``coefficient``, over the cells.

        :param local: The ``4`` by ``4`` matrix of one cell.
        :param coefficient: The weight of each cell, shape ``(cells_x * cells_y,)``.
        :returns: The matrix of the nodes.
        :raises ValueError: If ``coefficient`` does not have one value per cell.
        """
        if coefficient.shape != (self.cells_x * self.cells_y,):
            raise ValueError(
                f"need one coefficient per cell, {self.cells_x * self.cells_y}, "
                f"got shape {coefficient.shape}"
            )
        width = self.cells_x + 1
        base = (
            np.arange(self.cells_y)[:, None] * width + np.arange(self.cells_x)[None, :]
        ).ravel()
        corners = np.stack([base, base + 1, base + width, base + width + 1], axis=1)
        rows = np.repeat(corners, 4, axis=1)
        columns = np.tile(corners, (1, 4))
        values = coefficient[:, None] * local.ravel()[None, :]
        return scipy.sparse.coo_matrix(
            (values.ravel(), (rows.ravel(), columns.ravel())),
            shape=(self.nodes, self.nodes),
        ).tocsr()
