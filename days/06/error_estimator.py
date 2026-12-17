from dataclasses import dataclass
from typing import ClassVar, Self

import dolfinx.fem
import numpy as np
import ufl
from numpy.typing import NDArray

from poisson_solution import PoissonSolution


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
# housestyle: ignore[dataclass-unvalidated] built by of only, from a solution
class ErrorEstimator:
    """
    An estimate of the error of a solution, per triangle and per direction.

    The anisotropic estimator of Théophile Boinnard's code. The affine map from an
    equilateral triangle to a triangle ``K`` has the singular value decomposition
    ``R diag(s_1, s_2) Pᵀ``: ``K`` has size ``s_1`` along the first column ``r_1`` of
    ``R`` and size ``s_2 ≤ s_1`` along ``r_2``. Let ``e`` be the difference of the
    gradient of ``u_h`` and a smoother, averaged gradient (Zienkiewicz and Zhu), ``G_K``
    the integral of ``e eᵀ`` over ``K``, and ``[·]`` the jump across an edge. Direction
    ``i`` contributes

    ``(‖f_h‖_K + ‖[∂_n u_h]‖_∂K / (2 sqrt(s_2))) · s_i sqrt(r_iᵀ G_K r_i)``

    to the square of the estimated error. The residual of a linear element is ``f_h``
    alone, as its second derivatives vanish.

    It is an estimate, not a bound: the constant in front is unknown, and the averaged
    gradient stands in for the exact one. The difference of ``f`` and its interpolant
    ``f_h`` is not part of it.
    """

    REFERENCE_EDGE: ClassVar[float] = float(np.sqrt(3.0))
    """
    The edge length of the equilateral triangle that is mapped to ``K``.

    Its corners lie on the unit circle, so the edges of ``K`` have about the length
    ``REFERENCE_EDGE · s_i`` in direction ``r_i``.
    """

    directional: NDArray[np.float64]
    """The squared estimate in both directions of each triangle, shape ``(m, 2)``."""

    sizes: NDArray[np.float64]
    """The singular values ``s_1 ≥ s_2`` of each triangle, shape ``(m, 2)``."""

    gradient_error: NDArray[np.float64]
    """The matrices ``G_K``, shape ``(m, 2, 2)``."""

    energy_norm: float
    """The energy norm of the solution, the norm of its gradient."""

    @classmethod
    def of(cls, solution: PoissonSolution) -> Self:
        """
        Estimate the error in every triangle and direction.

        :param solution: The solution.
        :returns: The estimate.
        """
        function = solution.function
        mesh = function.function_space.mesh
        cellwise = ufl.TestFunction(dolfinx.fem.functionspace(mesh, ("DG", 0)))
        slope = ufl.grad(function)

        residual = cls._assemble(solution.source**2 * cellwise * ufl.dx)
        jump = ufl.jump(slope, ufl.FacetNormal(mesh))
        jumps = cls._assemble(jump**2 * (cellwise("+") + cellwise("-")) * ufl.dS)

        difference = slope - cls._averaged_gradient(solution)
        xx, xy, yy = (
            cls._assemble(difference[i] * difference[j] * cellwise * ufl.dx)
            for i, j in ((0, 0), (0, 1), (1, 1))
        )
        gradient_error = np.stack([xx, xy, xy, yy], axis=-1).reshape(-1, 2, 2)

        corners = np.moveaxis(solution.points[:, solution.triangles], 0, -1)
        first, second, third = corners[:, 0], corners[:, 1], corners[:, 2]
        maps = np.stack(
            [(second - first) / cls.REFERENCE_EDGE, (2 * third - second - first) / 3],
            axis=-1,
        )
        directions, sizes, _ = np.linalg.svd(maps)
        along = np.einsum("kai,kab,kbi->ki", directions, gradient_error, directions)
        # Rounding can make a vanishing quadratic form slightly negative.
        weights = sizes * np.sqrt(np.maximum(along, 0.0))
        strength = np.sqrt(residual) + 0.5 * np.sqrt(jumps / sizes[:, 1])

        energy = dolfinx.fem.assemble_scalar(
            dolfinx.fem.form(ufl.inner(slope, slope) * ufl.dx)
        )
        return cls(
            directional=strength[:, None] * weights,
            sizes=sizes,
            gradient_error=gradient_error,
            energy_norm=float(np.sqrt(energy)),
        )

    @property
    def total(self) -> NDArray[np.float64]:
        """The squared estimate of each triangle, shape ``(m,)``."""
        return np.hypot(self.directional[:, 0], self.directional[:, 1])

    @property
    def relative_error(self) -> float:
        """The estimated error over the norm of the solution, in the energy norm."""
        return float(np.sqrt(np.sum(self.total))) / self.energy_norm

    @staticmethod
    def _assemble(form: ufl.Form) -> NDArray[np.float64]:
        """
        Integrate over each triangle.

        :param form: A form that is linear in a piecewise constant test function.
        :returns: The integral over each triangle, shape ``(m,)``.
        """
        return dolfinx.fem.assemble_vector(dolfinx.fem.form(form)).array

    @staticmethod
    def _averaged_gradient(solution: PoissonSolution) -> dolfinx.fem.Function:
        """
        Average the gradient of ``u_h`` over the triangles around each node.

        :param solution: The solution, whose gradient is constant on each triangle.
        :returns: The continuous piecewise linear field whose value at a node is the
            mean over its triangles, weighted by their areas.
        """
        points, cells = solution.points, solution.triangles
        corners = points[:, cells]
        # The edge opposite corner i, turned by 90 degrees: 2 |K| times the gradient of
        # the hat function of that corner, for counter-clockwise corners.
        edges = np.roll(corners, 1, axis=2) - np.roll(corners, -1, axis=2)
        normals = np.stack([-edges[1], edges[0]])
        doubled_area = edges[0, :, 2] * edges[1, :, 0] - edges[1, :, 2] * edges[0, :, 0]
        weighted = np.einsum("dki,ki->dk", normals, solution.values[cells])

        nodes, count = cells.ravel(), points.shape[1]
        weight = np.bincount(nodes, np.repeat(doubled_area, 3), minlength=count)
        space = dolfinx.fem.functionspace(
            solution.function.function_space.mesh, ("Lagrange", 1, (2,))
        )
        averaged = dolfinx.fem.Function(space)
        # dolfinx numbers the nodes of the vector space as those of the scalar one.
        for axis in range(2):
            total = np.bincount(nodes, np.repeat(weighted[axis], 3), minlength=count)
            averaged.x.array[axis::2] = total / weight
        return averaged
