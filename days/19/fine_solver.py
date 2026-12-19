from dataclasses import dataclass

import numpy as np
import scipy.sparse
from gridlod import femsolver, world
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True, kw_only=True)
class FineSolver:
    """
    The reference solution: Q1 finite elements on the fine grid, solved directly.

    The problem is ``-∇·(a ∇u) = f`` on the unit square with ``u = 0`` on the
    boundary, ``a`` constant on each fine cell and ``f`` a Q1 function on the fine
    grid. gridlod's ``femsolver.solveFine`` assembles and solves it.
    """

    coarse_cells: int
    """The number of coarse cells along a side of the square, ``N_H``."""

    fine_per_coarse: int
    """The number of fine cells along a side of a coarse cell, ``n_f``."""

    def __post_init__(self) -> None:
        """
        Refuse a grid without cells.

        :raises ValueError: If ``coarse_cells`` or ``fine_per_coarse`` is below 1.
        """
        if self.coarse_cells < 1 or self.fine_per_coarse < 1:
            raise ValueError(
                "coarse_cells and fine_per_coarse must be at least 1, got "
                f"{self.coarse_cells} and {self.fine_per_coarse}"
            )

    @dataclass(frozen=True, slots=True, kw_only=True, eq=False)
    class Solution:
        """The reference solution and the energy of the problem."""

        values: NDArray[np.float64]
        """The nodal values of the solution, the first axis fastest."""

        stiffness: scipy.sparse.csc_matrix
        """The fine stiffness matrix ``A``, as gridlod assembled it."""

        def relative_energy_error(self, approximation: NDArray[np.float64]) -> float:
            """
            Return the energy norm of the error, relative to that of the solution.

            That is ``√(e·A e / u·A u)`` for ``e = approximation - u``.

            :param approximation: Nodal values of the approximation.
            :returns: The relative error.
            :raises ValueError: If ``approximation`` has the wrong shape.
            """
            if approximation.shape != self.values.shape:
                raise ValueError(
                    f"approximation has shape {approximation.shape}, need "
                    f"{self.values.shape}"
                )
            error = approximation - self.values
            return float(
                np.sqrt(
                    error
                    @ (self.stiffness @ error)
                    / (self.values @ (self.stiffness @ self.values))
                )
            )

    def solve(
        self, *, coefficient: NDArray[np.float64], source: NDArray[np.float64]
    ) -> Solution:
        """
        Solve the fine problem.

        :param coefficient: The value of ``a`` on each fine cell, the first axis
            fastest.
        :param source: The nodal values of ``f``, the first axis fastest.
        :returns: The solution.
        """
        domain = world.World(
            np.array([self.coarse_cells] * 2, dtype=np.int64),
            np.array([self.fine_per_coarse] * 2, dtype=np.int64),
        )
        values, stiffness, _ = femsolver.solveFine(
            domain, coefficient, source, None, domain.boundaryConditions
        )
        return self.Solution(values=values, stiffness=stiffness)
