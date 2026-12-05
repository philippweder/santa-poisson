import math
import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import ClassVar, Self

import numpy as np
import ufl
from dolfinx import fem
from dolfinx.mesh import Mesh, entities_to_geometry, exterior_facet_indices
from numpy.typing import NDArray

from globe_mesh import GlobeMesh
from harmonic_solution import HarmonicSolution


@dataclass(frozen=True, slots=True, kw_only=True)
class ReproductionCheck:
    """
    The solver run on a problem whose discrete solution is known up to rounding.

    The mesh is a regular hexagon of straight triangles and the data are those of
    ``Re(z^5)``, a harmonic polynomial of degree 5. On a straight mesh, Lagrange
    elements of degree 5 or more contain it, and its trace on each straight side is a
    polynomial of degree 5 in the side, so the interpolated data are exact. The
    function then solves the discrete problem, whose solution is unique, and the
    discrete solution is its interpolant, provided the quadrature is exact: the cells
    are affine and the integrands have degree at most twice that of the elements.
    Any difference at the degrees of freedom is rounding, or a defect of the method.

    ``run_curved`` repeats the check on the curved disc mesh of the picture. There the
    space of degree ``p`` carried through the quadratic map of a cell contains the
    polynomials in ``x`` and ``y`` of degree ``p // 2`` and in general no higher ones,
    since composing a polynomial of degree ``k`` with the map gives degree ``2 k``. So
    the polynomial is harmonic of degree 2, which degree 5 contains. Its trace on a
    curved side is of degree 4 in the side, so the interpolated data are exact. It is
    harmonic, so ``∫ ∇u · ∇v = ∮ v ∂u/∂n = 0`` for every ``v`` of the space that
    vanishes on the boundary, and the discrete solution is its interpolant, provided
    the quadrature is exact. The map ``F`` of a cell is quadratic, and the integrand
    is ``∇u · J⁻ᵀ ∇v̂ |det J|`` for the Jacobian ``J`` of ``F``. On a cell that is not
    inverted ``|det J| = det J``, and ``J⁻ᵀ det J`` is the cofactor matrix of ``J``,
    of degree 1. ``∇u`` has degree 1 in ``x`` and so 2 on the reference cell, and
    ``∇v̂`` has degree 4. The integrand is a polynomial of degree 7, so a quadrature
    rule of that degree is exact and a lower one is not. The straight hexagon needs
    degree 8, so it is the hexagon that guards the quadrature degree. The curved run
    guards the path through non-affine cells, and the degree of the geometry: with a
    geometry of degree 3 or more the polynomial is not in the space. The code relies
    on the quadrature degree that UFL estimates, which is above both thresholds. The
    curved run cannot see where the midpoints of the curved sides lie, since any
    quadratic map holds the polynomial, nor whether the sides are curved, since an
    affine map holds it too. ``run_area`` sees both: it compares the area of the
    cells with that of their boundary.

    The allowed difference is ``n * u * cond(A) * ||x_exact||`` for ``n`` unknowns,
    the unit roundoff ``u`` and the condition number in the induced max norm. It
    follows from the first-order perturbation bound of ``A x = b``: the computed
    ``x`` solves ``(A + E) x = b``, so ``A (x - x_exact) = -E x`` and
    ``||x - x_exact|| <= cond(A) * (||E|| / ||A||) * ||x||``, where ``||x||`` is
    replaced by ``||x_exact||`` at second order in ``E``. The interpolant
    ``x_exact`` is taken as exactly the solution of ``A`` (the exact-quadrature
    argument above), and the rounding of the right-hand side is not separated from
    ``E``. The one assumption is ``||E|| / ||A|| <= n * u``, admitted as a
    heuristic in ``BACKWARD_ERROR_PER_UNKNOWN``.
    """

    MIN_DEGREE: ClassVar[int] = 5
    """
    The smallest degree of elements that contain the hexagon polynomial.

    The curved check needs degree 4.
    """

    SIZE: ClassVar[float] = 0.8
    """
    The target edge length of the hexagon mesh, in units of its circumradius.

    It is fixed, not the picture's size: the condition number is computed densely, in
    cubic time, and the mesh still has interior edges.
    """

    BACKWARD_ERROR_PER_UNKNOWN: ClassVar[float] = sys.float_info.epsilon / 2
    """
    The coefficient of ``n`` in ``||E|| / ||A||``: the unit roundoff, eps / 2.
    A heuristic, not a bound: one rounding per unknown stands in for the growth factor
    of the elimination and the quadrature roundings of the assembly, which are not
    bounded here.
    """

    SIDE_NODES: ClassVar[int] = 3
    """The nodes of a quadratic boundary side: its two end points and its midpoint."""

    ROUNDING_PER_TERM: ClassVar[float] = 4.0 * sys.float_info.epsilon
    """
    The relative rounding charged to each cell and boundary side in ``run_area``.

    A heuristic: summing ``N`` terms rounds to ``N u`` times their absolute sum at
    worst (Higham, eq. 4.4), here the area, and 4 ε per term is a round margin.
    """

    measured: float
    """The largest difference to the exact polynomial; for ``run_area``, to the area."""

    allowed: float
    """
    The largest difference that rounding explains.

    Through the conditioning of the solve, or through the sums of the area.
    """

    def __post_init__(self) -> None:
        """
        Refuse an allowed difference that is not positive and finite.

        :raises ValueError: If ``allowed`` is not positive and finite.
        """
        if not (math.isfinite(self.allowed) and self.allowed > 0.0):
            raise ValueError(f"allowed must be positive and finite, got {self.allowed}")

    @staticmethod
    def polynomial(points: NDArray[np.float64]) -> NDArray[np.float64]:
        """
        Return ``Re(z^5) = x^5 - 10 x^3 y^2 + 5 x y^4`` for ``z = x + i y``.

        :param points: The points, of shape ``(3, n)``, the last row unused.
        :returns: The ``n`` values.
        """
        x, y = points[0], points[1]
        return x**5 - 10.0 * x**3 * y**2 + 5.0 * x * y**4

    @staticmethod
    def quadratic(points: NDArray[np.float64]) -> NDArray[np.float64]:
        """
        Return ``1 + x + 2 y + x^2 - y^2 + 3 x y``, harmonic of degree 2.

        It is a combination of the harmonic polynomials of degree at most 2, each with
        a nonzero coefficient.

        :param points: The points, of shape ``(3, n)``, the last row unused.
        :returns: The ``n`` values.
        """
        x, y = points[0], points[1]
        return 1.0 + x + 2.0 * y + x**2 - y**2 + 3.0 * x * y

    @classmethod
    def run(cls, *, degree: int) -> Self:
        """
        Solve the problem on the hexagon and compare with the polynomial.

        :param degree: The degree of the elements, at least ``MIN_DEGREE``.
        :returns: The measured and the allowed difference.
        :raises RuntimeError: If the allowed difference is not below the size of the
            polynomial, so that the zero function would pass, or if the measured
            difference exceeds the allowed one, or is NaN.
        :raises petsc4py.PETSc.Error: If the factorisation of the solver fails.
        :raises ValueError: If the allowed difference is not positive and finite,
            which is the case for a matrix that is singular to working precision
            but still factored.
        """
        return cls._reproduce(
            mesh=GlobeMesh(size=cls.SIZE).hexagon(),
            degree=degree,
            boundary_data=cls.polynomial,
            name="Re(z^5)",
        )

    @classmethod
    def run_curved(cls, *, mesh: Mesh, degree: int) -> Self:
        """
        Solve on curved cells and compare with a harmonic polynomial.

        The condition number is computed densely, as in ``run``, so the cost is cubic
        in the unknowns: it suits the few elements of the picture, and a much finer
        disc makes the call slow and its dense matrix large.

        :param mesh: The mesh of the disc, of cells with quadratic geometry.
        :param degree: The degree of the elements, at least ``MIN_DEGREE``.
        :returns: The measured and the allowed difference.
        :raises RuntimeError: As ``run``.
        :raises petsc4py.PETSc.Error: If the factorisation of the solver fails.
        :raises ValueError: If the allowed difference is not positive and finite.
        """
        return cls._reproduce(
            mesh=mesh,
            degree=degree,
            boundary_data=cls.quadratic,
            name="a harmonic polynomial of degree 2 on the curved disc",
        )

    @classmethod
    def run_area(cls, *, mesh: Mesh) -> Self:
        """
        Compare the area of the cells of the unit disc with that of their boundary.

        The area of a union of cells depends on its boundary alone, since the sides
        between two cells cancel. Take a curved boundary side with its end points on
        the unit circle and its midpoint on the circle halfway between them, so that
        the side is the parabola through the three points, whose tangent at the
        midpoint is parallel to the chord. The side spans the angle ``2 θ`` at the
        centre, and ``sin θ`` is half the chord. By Archimedes the parabola and the
        chord enclose four thirds of the area of the triangle on them with the
        midpoint as apex, so the side adds ``sin θ cos θ + 4/3 sin θ (1 - cos θ)`` to
        the area: the triangle of the side and the centre, and the segment. The area
        of the cells is the sum over the boundary sides. Straight sides lack the
        segments, and a midpoint off the circle or a different radius changes the
        area of the cells.

        The allowed difference charges ``ROUNDING_PER_TERM`` of the area to each cell,
        for the assembly, and to each boundary side, for the sum above.

        :param mesh: The mesh of the unit disc, with quadratic boundary sides.
        :returns: The difference of the areas and the allowed difference.
        :raises RuntimeError: If the boundary sides are not quadratic, or the difference
            exceeds the allowed one, or is NaN.
        :raises ValueError: If the allowed difference is not positive and finite.
        """
        area = float(fem.assemble_scalar(fem.form(fem.Constant(mesh, 1.0) * ufl.dx)))

        facet_dim = mesh.topology.dim - 1
        mesh.topology.create_connectivity(facet_dim, mesh.topology.dim)
        facets = exterior_facet_indices(mesh.topology)
        # The three nodes of a quadratic side: the end points and the midpoint.
        nodes = mesh.geometry.x[entities_to_geometry(mesh, facet_dim, facets)]
        if nodes.shape[1] != cls.SIDE_NODES:
            raise RuntimeError(
                f"the boundary sides of the disc mesh have {nodes.shape[1]} nodes, "
                f"quadratic sides have {cls.SIDE_NODES}: the sides are not quadratic"
            )
        # The end points are farthest apart: the midpoint lies between them.
        chords = np.max(
            [
                np.linalg.norm(nodes[:, i] - nodes[:, j], axis=1)
                for i, j in ((0, 1), (0, 2), (1, 2))
            ],
            axis=0,
        )
        sine = chords / 2.0
        cosine = np.sqrt(1.0 - sine**2)
        expected = float(np.sum(sine * cosine + 4.0 / 3.0 * sine * (1.0 - cosine)))

        terms = mesh.topology.index_map(mesh.topology.dim).size_local + facets.size
        check = cls(
            measured=abs(area - expected),
            allowed=terms * cls.ROUNDING_PER_TERM * expected,
        )
        if not check.measured <= check.allowed:
            raise RuntimeError(
                "the area of the disc mesh is not that of its curved boundary: "
                f"measured {check.measured:.3e}, allowed {check.allowed:.3e}"
            )

        return check

    @classmethod
    def _reproduce(
        cls,
        *,
        mesh: Mesh,
        degree: int,
        boundary_data: Callable[[NDArray[np.float64]], NDArray[np.float64]],
        name: str,
    ) -> Self:
        """
        Solve for the data of a harmonic polynomial and compare with its interpolant.

        :param mesh: The mesh of the domain.
        :param degree: The degree of the elements.
        :param boundary_data: The polynomial, which is also the boundary datum.
        :param name: The description of the polynomial, for the message of a failure.
        :returns: The measured and the allowed difference.
        :raises RuntimeError: If the allowed difference is not below the size of the
            polynomial, so that the zero function would pass, or if the measured
            difference exceeds the allowed one, or is NaN.
        :raises petsc4py.PETSc.Error: If the factorisation of the solver fails.
        :raises ValueError: If the allowed difference is not positive and finite.
        """
        solution = HarmonicSolution.solve(
            mesh=mesh, degree=degree, boundary_data=boundary_data
        )
        exact = fem.Function(solution.function.function_space)
        exact.interpolate(boundary_data)
        unknowns = solution.matrix.shape[0]

        size = float(np.max(np.abs(exact.x.array)))
        check = cls(
            measured=float(np.max(np.abs(solution.function.x.array - exact.x.array))),
            allowed=unknowns
            * cls.BACKWARD_ERROR_PER_UNKNOWN
            * solution.condition
            * size,
        )
        # The zero function differs from the polynomial by ``size`` at some node, so a
        # bound at or above it excludes nothing. A solver whose matrix is nearly
        # singular, such as one that integrates too coarsely, makes the condition
        # number and with it the bound huge. Written as a negation, so NaN fails too.
        if not check.allowed < size:
            raise RuntimeError(
                f"the allowed difference {check.allowed:.3e} is not below the size "
                f"{size:.3e} of {name}, so it does not exclude the zero function; the "
                f"condition number of the matrix is {solution.condition:.3e}"
            )
        if not check.measured <= check.allowed:
            raise RuntimeError(
                f"the solver does not reproduce {name}: measured {check.measured:.3e}"
                f", allowed {check.allowed:.3e}"
            )

        return check
