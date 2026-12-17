import sys
from dataclasses import dataclass
from typing import ClassVar

import dolfinx.fem
import dolfinx.fem.petsc
import dolfinx.mesh
import dolfinx_mpc
import numpy as np
import ufl
from mpi4py import MPI
from numpy.typing import NDArray

from knit_coefficient import KnitCoefficient


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
# housestyle: ignore[dataclass-unvalidated] any pattern is legal; its class validates it
class CellProblem:
    """
    The cell problems of periodic homogenisation, in P1 elements on the unit cell.

    For ``j = 1, 2`` the corrector ``χ_j`` is periodic and solves
    ``-∇·(a (∇χ_j + e_j)) = 0`` on ``Y = [0, 1]^2``, in the weak form
    ``∫ a ∇χ_j·∇v = -∫ a e_j·∇v`` for periodic ``v``. The homogenised matrix is
    ``A*_ij = ∫ a (e_i + ∇χ_i)·(e_j + ∇χ_j)``.

    Periodicity is imposed with ``dolfinx_mpc`` in three parts, so that every node of
    the right and top edges is tied to one node of the left and bottom edges, and no
    node is tied twice: the right edge without its top end is tied to the left edge,
    the top edge without its right end to the bottom edge, and the corner ``(1, 1)``
    to ``(0, 0)``. Tying both whole edges ties the corner twice, and tying no corner
    leaves it free; both gave a wrong ``A*`` on the laminate of ``LaminateCheck``,
    where the exact value is known.

    The solution is determined up to a constant, which is removed by fixing one
    interior node at 0, and afterwards the mean of ``χ_j`` is subtracted, which
    changes no gradient. The fixed node is the one nearest to ``PIN_POINT``, and it
    is not a periodic node. ``dolfinx_mpc`` drops a slave node that carries a
    Dirichlet condition from the constraints (``PeriodicConstraint.h`` of dolfinx_mpc
    0.11, "Remove dofs in Dirichlet bcs"), so fixing a slave corner or edge node
    silently removes its constraint: with the corner ``(1, 1)`` fixed, ``A*`` equals
    that of a solve without the corner constraint. Fixing a master node, the corner
    ``(0, 0)`` for one, also gave a wrong ``A*`` from a periodic corrector; the cause
    there is not established here.

    The linear system is solved by a direct LU factorisation, in serial.
    """

    PETSC_PREFIX: ClassVar[str] = "day17_cell_"
    """The options prefix of the PETSc objects of one solve."""

    PETSC_OPTIONS: ClassVar[dict[str, str | bool]] = {
        "ksp_type": "preonly",
        "pc_type": "lu",
        "ksp_error_if_not_converged": True,
    }
    """Direct LU, with an error if PETSc reports a failed solve; no iteration runs."""

    PIN_POINT: ClassVar[tuple[float, float]] = (0.3, 0.4)
    """
    The point nearest to which the constant is fixed.

    It is off every symmetry axis of the snowflake; at the centre the fixed value
    would be the mean of ``χ_j`` by symmetry, and the mean subtraction not seen to run.
    """

    EPSILON: ClassVar[float] = sys.float_info.epsilon
    """The machine epsilon of ``float64``, the unit of the rounding terms."""

    ROUNDING_FACTOR: ClassVar[float] = 8.0
    """
    The factor ``c`` of ``Solution.rounding``; a heuristic.

    A round margin with no bound behind it, for the rounding of the cell gradients and
    the mesh coordinates, which grows with the squares along a side.
    """

    coefficient: KnitCoefficient
    """The coefficient of one period, which sets the mesh of the cell."""

    @dataclass(frozen=True, slots=True, kw_only=True, eq=False)
    class Solution:
        """
        The correctors of the cell and the matrix they give.

        An integral of the solution over the cell, as an entry of ``A*`` is, is a sum
        of one term for each of the ``n`` triangles. By the bound for recursive
        summation (Higham, doi:10.1137/1.9780898718027, eq. (4.4)) its rounding error
        is at most ``(n - 1) u Σ|terms|`` to first order in ``u = ε / 2``. The sum of
        the absolute terms is ``A*_ii`` for ``A*_ii``, whose terms are not negative,
        and at most ``√(A*_ii A*_jj)`` for ``A*_ij``, by the Cauchy-Schwarz
        inequality over the triangles. ``rounding`` returns ``c ε n size``, with
        ``c`` the ``ROUNDING_FACTOR``, which is at least ``2 c`` times that bound.

        The error of the solve is of second order. ``A*_ii`` is the minimum over
        periodic ``χ`` of ``∫ a |e_i + ∇χ|^2``, so an error ``δ`` in the corrector
        that is periodic changes it by ``∫ a |∇δ|^2`` and by no first-order term, and
        ``A*_ij`` by ``∫ a ∇δ_i·∇δ_j``. The computed corrector is periodic to a few
        units of rounding, which adds a first-order term of that size. Both are far
        below the rounding of the sum, and are absorbed in ``c``, not bounded here.
        """

        coefficient: dolfinx.fem.Function
        """The coefficient on the mesh of the cell, in discontinuous P0."""

        correctors: tuple[dolfinx.fem.Function, dolfinx.fem.Function]
        """The correctors ``χ_1`` and ``χ_2`` in P1, with their mean subtracted."""

        shifts: tuple[float, float]
        """The means that were subtracted from ``χ_1`` and ``χ_2``."""

        matrix: NDArray[np.float64]
        """The homogenised matrix ``A*``, shape ``(2, 2)``."""

        def __post_init__(self) -> None:
            """
            Refuse a matrix that is not of shape ``(2, 2)`` or not finite.

            :raises ValueError: If ``matrix`` is not a finite array of shape ``(2, 2)``.
            """
            if self.matrix.shape != (2, 2) or not np.all(np.isfinite(self.matrix)):
                raise ValueError(f"matrix must be finite and 2 by 2, got {self.matrix}")

        @property
        def triangles(self) -> int:
            """The number of triangles of the mesh of the cell."""
            mesh = self.coefficient.function_space.mesh
            return int(mesh.topology.index_map(mesh.topology.dim).size_local)

        def rounding(self, *, size: float) -> float:
            """
            Return the rounding error of an integral over the cell, ``c ε n size``.

            :param size: The bound on the sum of the absolute terms of the integral.
            :returns: The rounding error that the integral may have.
            """
            return (
                CellProblem.ROUNDING_FACTOR
                * CellProblem.EPSILON
                * self.triangles
                * size
            )

    def solve(self) -> Solution:
        """
        Solve the two cell problems and assemble ``A*``.

        :returns: The correctors, the subtracted means and the matrix.
        """
        cells = self.coefficient.cells
        mesh = dolfinx.mesh.create_unit_square(
            MPI.COMM_WORLD, cells, cells, dolfinx.mesh.CellType.triangle
        )
        coefficient = self.coefficient.function(mesh, periods=1)
        space = dolfinx.fem.functionspace(mesh, ("Lagrange", 1))

        coordinates = space.tabulate_dof_coordinates()[:, :2]
        pin = np.argmin(np.sum((coordinates - self.PIN_POINT) ** 2, axis=1))
        fixed = dolfinx.fem.dirichletbc(
            dolfinx.default_scalar_type(0.0), np.array([pin], dtype=np.int32), space
        )

        constraint = dolfinx_mpc.MultiPointConstraint(space)
        constraint.create_periodic_constraint_geometrical(
            space, self._right_edge, lambda x: self._shifted(x, 1.0, 0.0), [fixed]
        )
        constraint.create_periodic_constraint_geometrical(
            space, self._top_edge, lambda x: self._shifted(x, 0.0, 1.0), [fixed]
        )
        constraint.create_periodic_constraint_geometrical(
            space, self._corner, lambda x: self._shifted(x, 1.0, 1.0), [fixed]
        )
        constraint.finalize()

        trial = ufl.TrialFunction(space)
        test = ufl.TestFunction(space)
        directions = (ufl.as_vector((1.0, 0.0)), ufl.as_vector((0.0, 1.0)))
        correctors: list[dolfinx.fem.Function] = []
        shifts: list[float] = []
        for direction in directions:
            problem = dolfinx_mpc.LinearProblem(
                ufl.inner(coefficient * ufl.grad(trial), ufl.grad(test)) * ufl.dx,
                -ufl.inner(coefficient * direction, ufl.grad(test)) * ufl.dx,
                constraint,
                bcs=[fixed],
                petsc_options_prefix=self.PETSC_PREFIX,
                petsc_options=self.PETSC_OPTIONS,
            )
            corrector = problem.solve()
            mean = float(
                dolfinx.fem.assemble_scalar(dolfinx.fem.form(corrector * ufl.dx))
            )
            corrector.x.array[:] -= mean
            correctors.append(corrector)
            shifts.append(mean)

        matrix = np.array(
            [
                [
                    dolfinx.fem.assemble_scalar(
                        dolfinx.fem.form(
                            coefficient
                            * ufl.inner(
                                first + ufl.grad(chi_first),
                                second + ufl.grad(chi_second),
                            )
                            * ufl.dx
                        )
                    )
                    for second, chi_second in zip(directions, correctors, strict=True)
                ]
                for first, chi_first in zip(directions, correctors, strict=True)
            ],
            dtype=np.float64,
        )
        return self.Solution(
            coefficient=coefficient,
            correctors=(correctors[0], correctors[1]),
            shifts=(shifts[0], shifts[1]),
            matrix=matrix,
        )

    @staticmethod
    def _right_edge(x: NDArray[np.float64]) -> NDArray[np.bool_]:
        """
        Locate the nodes of the right edge, without its top end.

        :param x: The points, shape ``(3, n)``.
        :returns: One flag per point.
        """
        return np.isclose(x[0], 1.0) & ~np.isclose(x[1], 1.0)

    @staticmethod
    def _top_edge(x: NDArray[np.float64]) -> NDArray[np.bool_]:
        """
        Locate the nodes of the top edge, without its right end.

        :param x: The points, shape ``(3, n)``.
        :returns: One flag per point.
        """
        return np.isclose(x[1], 1.0) & ~np.isclose(x[0], 1.0)

    @staticmethod
    def _corner(x: NDArray[np.float64]) -> NDArray[np.bool_]:
        """
        Locate the corner ``(1, 1)``.

        :param x: The points, shape ``(3, n)``.
        :returns: One flag per point.
        """
        return np.isclose(x[0], 1.0) & np.isclose(x[1], 1.0)

    @staticmethod
    def _shifted(
        x: NDArray[np.float64], across: float, up: float
    ) -> NDArray[np.float64]:
        """
        Move the points by ``(-across, -up)``, to their images on the other side.

        :param x: The points, shape ``(3, n)``.
        :param across: The shift along the first axis, subtracted.
        :param up: The shift along the second axis, subtracted.
        :returns: The images, a new array of the shape of ``x``.
        """
        image = x.copy()
        image[0] -= across
        image[1] -= up
        return image
