import sys
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import scipy.sparse
import scipy.sparse.linalg
from numpy.typing import NDArray

from advent.shapes.triangle_mesh import TriangleMesh
from dual_mesh import DualMesh
from finite_volume_system import FiniteVolumeSystem
from panes import Panes


@dataclass(frozen=True, slots=True, kw_only=True)
class SanityCheck:
    """
    The four checks that a wrong window must fail before its figure is written.

    Linear exactness: with conductivity 1, load 0 and the boundary values of a plane,
    the scheme with unclipped circumcentric faces returns the plane at every interior
    vertex, since it equals the stiffness matrix of linear finite elements on a
    Delaunay mesh. A flux through any other face, as a face between centroids, is
    not consistent for a plane and breaks this by far more than rounding. Pane areas:
    the clipped panes tile the window, so their areas sum to its area. Quadratic
    exactness and series conduction are the two checks that the first does not make:
    a plane has load 0 and conductivity 1, so it passes a scheme whose weights are all
    scaled by one factor, and one that averages the two conductivities of a face by
    another mean than the harmonic one. Each check allows a bound from the precision
    of ``float64`` and one admitted heuristic factor, and a failure raises
    ``RuntimeError`` naming the measured and the allowed value.

    Precision contract: everything is ``float64``, and the bounds are heuristic: they
    were observed to hold for the default build of the libraries, with no fast-math
    flag.
    """

    EPSILON: ClassVar[float] = sys.float_info.epsilon
    """The machine epsilon of ``float64``, the unit that the bounds are made of."""

    PLANE: ClassVar[tuple[float, float, float]] = (0.3, 1.7, -2.1)
    """The coefficients ``(a, b, c)`` of the plane ``a + b x + c y``."""

    SOLVE_FACTOR: ClassVar[float] = 8.0
    """
    Twice the relative perturbation of the system that three of the checks allow.

    The unit is ``EPSILON``. A heuristic, not derived: see ``check_linear_exactness``
    for the sources of the perturbation; 8 allows a few of each.
    """

    AREA_FACTOR: ClassVar[float] = 16.0
    """
    The corners per pane that ``check_pane_areas`` allows for, in ``EPSILON`` each.

    A heuristic: a Voronoi cell of a Delaunay mesh has six sides on average, and 16
    is a little over twice that, for the roundings ``check_pane_areas`` leaves out.
    """

    LAYERS: ClassVar[tuple[float, ...]] = (4.0, 0.25, 1.0, 2.0, 0.5, 4.0, 0.25, 1.0)
    """
    The conductivity of each column of vertices of the layered strip, left to right.

    Neighbouring values differ by up to a factor 16, so the arithmetic and the
    harmonic mean of a face differ by far more than rounding.
    """

    STRIP_ROWS: ClassVar[int] = 3
    """The vertices per column of the layered strip, at least 3."""

    dual: DualMesh
    """The dual mesh of the window."""

    panes: Panes
    """The panes of the window."""

    area: float
    """The area of the window."""

    def __post_init__(self) -> None:
        """
        Check that the panes belong to the vertices of the mesh and the area is real.

        :raises ValueError: If the number of panes differs from the number of
            vertices, or ``area`` is not positive and finite.
        """
        if self.panes.areas.size != self.dual.on_boundary.size:
            raise ValueError(
                f"{self.panes.areas.size} panes for {self.dual.on_boundary.size} "
                "vertices, one each expected"
            )
        if not 0.0 < self.area < np.inf:
            raise ValueError(f"area must be positive and finite, got {self.area}")

    def run(self) -> None:
        """
        Run all four checks.

        :raises RuntimeError: If the scheme is not exact for a plane or for a
            quadratic, does not conduct through layers as resistors in series, or the
            areas of the panes do not add up to the area of the window.
        """
        self.check_linear_exactness()
        self.check_quadratic_exactness()
        self.check_series_conduction()
        self.check_pane_areas()

    def check_linear_exactness(self) -> None:
        """
        Solve for the plane and compare the interior values with it.

        The measured value is the largest absolute error at an interior vertex. The
        allowed value is ``SOLVE_FACTOR * EPSILON * cond * max|g|``, with ``cond`` the
        estimated condition number of the matrix in the maximum norm and ``g`` the
        plane at the vertices.

        Suppose the solver returns the exact solution ``x + dx`` of ``(A + dA)(x + dx)
        = b + db``, with ``|dA| <= e |A|`` and ``|db| <= e |b|`` in the maximum norm.
        Then ``dx = inv(A) (db - dA x)``, and with ``|b| <= |A| |x|`` the error is at
        most ``2 e cond |x|`` to first order, valid while ``e cond`` is below 1. The
        solution ``x``, the plane at the interior vertices, is at most ``max|g|`` in
        size. So ``SOLVE_FACTOR`` stands for ``2 e / EPSILON``. The perturbation ``e``
        comes from the rounding of the weights (circumcentres, and the difference of
        two of them, which is larger for flat triangles), of the right-hand side and
        of the factorisation; it is not bounded here, and the factor is a heuristic.
        The estimate of ``cond`` is a lower bound of the true value, and the factor
        absorbs the difference too.

        :raises RuntimeError: If the measured value exceeds the allowed value.
        """
        x, y = self.dual.mesh.points
        a, b, c = self.PLANE
        plane = a + b * x + c * y
        system = FiniteVolumeSystem.assemble(
            dual=self.dual,
            conductivity=np.ones(plane.size),
            load=np.zeros(plane.size),
            dirichlet=plane,
        )

        measured = float(np.max(np.abs(system.solve() - plane)[system.unknowns]))
        allowed = (
            self.SOLVE_FACTOR
            * self.EPSILON
            * self._condition_estimate(system.matrix)
            * float(np.max(np.abs(plane)))
        )
        if not measured <= allowed:
            raise RuntimeError(
                f"linear exactness failed: the largest error at an interior vertex is "
                f"{measured:.3e}, above the allowed {allowed:.3e}"
            )

    def check_quadratic_exactness(self) -> None:
        """
        Solve for ``-(x² + y²)`` with its load and compare the interior values with it.

        The conductivity is 1, the boundary values are those of the function ``g``, and
        the load of a vertex is ``4`` times the area of its control volume, the integral
        of ``-Δg = 4``. The measured value is the largest absolute error at an interior
        vertex, and the allowed value is the one of ``check_linear_exactness`` for
        this system and ``g``, with the same derivation.

        The scheme is exact for ``g``. Let ``n`` be the unit vector from vertex ``i``
        to vertex ``j``, ``h`` the length of the edge and ``m`` its midpoint. The face
        lies on the perpendicular bisector of the edge, so ``x · n = m · n`` along it,
        and the normal derivative of ``g`` there is the constant ``-2 m · n``. The exact
        flux out of the control volume through the face is ``2 |F| m · n``, with
        ``|F|`` the length of the face. The flux of the scheme is ``|F| / h`` times
        ``g_i - g_j = (x_j - x_i) · (x_j + x_i) = 2 h m · n``, the same. The faces of a
        vertex close up into the boundary of its control volume ``V_i``, so the
        divergence theorem gives ``sum_j flux_ij = -∫ Δg = 4 |V_i|``: the load. This
        counts a face length as positive, as the scheme does, which holds on a
        Delaunay mesh. All weights scaled by one factor change the balance, so the
        check finds that, where a plane with load 0 does not.

        The area ``|V_i|`` is not read from the panes, which are clipped to the window
        where a face is not. It is the sum over the triangles at ``i`` of
        ``cot θ h² / 8`` for the edge ``ij`` opposite the corner ``θ``, see
        ``_cell_areas``, whose code uses neither the faces nor the circumcentres. Its
        rounding is one more perturbation of the right-hand side, which
        ``SOLVE_FACTOR`` absorbs.

        :raises RuntimeError: If the measured value exceeds the allowed value.
        """
        x, y = self.dual.mesh.points
        exact = -(x**2 + y**2)
        system = FiniteVolumeSystem.assemble(
            dual=self.dual,
            conductivity=np.ones(exact.size),
            load=4.0 * self._cell_areas(self.dual.mesh),
            dirichlet=exact,
        )

        measured = float(np.max(np.abs(system.solve() - exact)[system.unknowns]))
        allowed = (
            self.SOLVE_FACTOR
            * self.EPSILON
            * self._condition_estimate(system.matrix)
            * float(np.max(np.abs(exact)))
        )
        if not measured <= allowed:
            raise RuntimeError(
                f"quadratic exactness failed: the largest error at an interior vertex "
                f"is {measured:.3e}, above the allowed {allowed:.3e}"
            )

    def check_series_conduction(self) -> None:
        """
        Solve for heat through a layered strip and compare it with resistors in series.

        The strip is ``len(LAYERS)`` columns of ``STRIP_ROWS`` vertices, each square
        between neighbouring vertices cut by a diagonal; see ``_layered_strip``. The
        vertices of column ``c`` have the conductivity ``LAYERS[c]`` and the value
        ``u_c`` defined below, fixed on the boundary of the strip and unknown at the
        interior vertex of each inner column. The load is 0. The measured value is the
        largest absolute error at an unknown vertex, and the allowed value is that of
        ``check_linear_exactness`` for this system and ``max|u| = 1``, with the same
        derivation.

        The reference is the physics of resistors in series, with no mean of two
        conductivities in it. Heat goes from column ``c`` to column ``c + 1`` through
        half a unit of length of the layer ``c`` and half a unit of the layer
        ``c + 1``, across a face of length 1, so the resistance is
        ``(1 / LAYERS[c] + 1 / LAYERS[c + 1]) / 2``. The vertices of a column have one
        value, so no heat flows along a column, and the flux is the same through every
        face. The value of column ``c`` is then ``u_c = R_c / R_last``, with ``R_c``
        the sum of the resistances from the first column to column ``c``, so that
        ``u = 0`` at the first column and ``u = 1`` at the last. The scheme with the
        harmonic mean has that resistance for each face, and returns ``u``. The
        arithmetic mean differs from the harmonic mean for any two conductivities that
        differ, so its resistances and its values differ. The rounding of the sums of
        the reference is one more perturbation that ``SOLVE_FACTOR`` absorbs.

        :raises RuntimeError: If the measured value exceeds the allowed value.
        """
        layers = np.array(self.LAYERS)
        resistance = np.concatenate(
            [[0.0], np.cumsum(0.5 * (1.0 / layers[:-1] + 1.0 / layers[1:]))]
        )
        exact = np.repeat(resistance / resistance[-1], self.STRIP_ROWS)
        system = FiniteVolumeSystem.assemble(
            dual=self._layered_strip(layers.size),
            conductivity=np.repeat(layers, self.STRIP_ROWS),
            load=np.zeros(exact.size),
            dirichlet=exact,
        )

        measured = float(np.max(np.abs(system.solve() - exact)[system.unknowns]))
        allowed = (
            self.SOLVE_FACTOR * self.EPSILON * self._condition_estimate(system.matrix)
        )
        if not measured <= allowed:
            raise RuntimeError(
                f"series conduction failed: the largest error at an unknown vertex "
                f"of the layered strip is {measured:.3e}, above the allowed "
                f"{allowed:.3e}"
            )

    def check_pane_areas(self) -> None:
        """
        Compare the sum of the pane areas with the area of the window.

        The measured value is the absolute difference. The allowed value is
        ``AREA_FACTOR * EPSILON * n * m**2`` for ``n`` panes and ``m`` the largest
        absolute coordinate of a corner. The area of a pane is a sum over its corners
        of products of coordinates, each of size ``m**2`` at most and rounded with a
        relative error of ``EPSILON`` at most, so the area is off by about
        ``EPSILON * m**2`` per corner, before the roundings of the sums and
        differences of the products, which are not counted. ``AREA_FACTOR`` is a
        heuristic number of such corners allowed per pane. The errors of the ``n``
        panes are added as in the worst case, not as independent errors, which would
        be a probabilistic bound. The errors of the corners themselves, from the
        Voronoi and clipping steps, are not bounded here either.

        :raises RuntimeError: If the measured value exceeds the allowed value.
        """
        measured = abs(float(np.sum(self.panes.areas)) - self.area)
        largest = max(float(np.max(np.abs(ring))) for ring in self.panes.rings)
        allowed = self.AREA_FACTOR * self.EPSILON * self.panes.areas.size * largest**2
        if not measured <= allowed:
            raise RuntimeError(
                f"the pane areas failed to add up: they differ from the window area by "
                f"{measured:.3e}, above the allowed {allowed:.3e}"
            )

    @staticmethod
    def _cell_areas(mesh: TriangleMesh) -> NDArray[np.float64]:
        """
        Return the area of the unclipped control volume of each vertex.

        On a Delaunay triangulation the control volume of vertex ``i`` is cut into one
        triangle per edge ``ij``, with ``i`` as the apex and the face as the base.
        The base has length ``h (cot φ + cot ψ) / 2``, with ``h`` the length of the edge
        and ``φ`` and ``ψ`` the angles opposite to it, and the height is ``h / 2``,
        since the face is on the perpendicular bisector of the edge. The area is
        ``h² (cot φ + cot ψ) / 8``, so a triangle gives ``cot θ h² / 8`` to each
        end of the edge opposite its corner ``θ``. The sum is the area for the vertices
        whose triangles all belong to the triangulation, the interior ones; the value
        at a boundary vertex is not used. The cross product that divides the dot
        product is positive, since the triangles are counter-clockwise.

        :param mesh: The triangulation, Delaunay.
        :returns: The sum of the areas that the triangles give to each vertex, shape
            ``(n,)``.
        """
        points = mesh.points.T
        areas = np.zeros(points.shape[0])
        corners = TriangleMesh.TRIANGLE_VERTICES
        for corner in range(corners):
            first = mesh.triangles[:, (corner + 1) % corners]
            second = mesh.triangles[:, (corner + 2) % corners]
            apex = points[mesh.triangles[:, corner]]
            to_first, to_second = points[first] - apex, points[second] - apex
            cross = to_first[:, 0] * to_second[:, 1] - to_first[:, 1] * to_second[:, 0]
            cotangent = np.sum(to_first * to_second, axis=1) / cross
            edge_sq = np.sum((points[second] - points[first]) ** 2, axis=1)
            share = cotangent * edge_sq / 8.0
            np.add.at(areas, first, share)
            np.add.at(areas, second, share)
        return areas

    @classmethod
    def _layered_strip(cls, columns: int) -> DualMesh:
        """
        Return the dual of a strip of unit squares, each cut by its rising diagonal.

        The vertices are ``(c, r)`` for ``c < columns`` and ``r < STRIP_ROWS``, numbered
        ``STRIP_ROWS * c + r``, at the point ``(c, r)``. The boundary is the border of
        the rectangle, so the interior vertices are those with ``0 < c < columns - 1``
        and ``0 < r < STRIP_ROWS - 1``. The circumcentre of a right triangle is the
        middle of its hypotenuse, so the face of an edge between two squares joins their
        centres, and has length 1 for a side of a square and length 0 for a diagonal,
        whose two triangles share the hypotenuse. The coordinates are integers, so the
        centres are exact. The strip is Delaunay: the four corners of a square lie on
        one circle, and either diagonal is allowed.

        :param columns: The number of columns, at least 3.
        :returns: The dual mesh of the strip.
        """
        rows = cls.STRIP_ROWS
        points = np.array(
            [np.repeat(np.arange(columns), rows), np.tile(np.arange(rows), columns)],
            dtype=np.float64,
        )
        column, row = np.meshgrid(
            np.arange(columns - 1), np.arange(rows - 1), indexing="ij"
        )
        low_left = (rows * column + row).ravel()
        low_right, up_right = low_left + rows, low_left + rows + 1
        up_left = low_left + 1
        triangles = np.concatenate(
            [
                np.column_stack([low_left, low_right, up_right]),
                np.column_stack([low_left, up_right, up_left]),
            ]
        )
        bottom = rows * np.arange(columns)
        left = np.arange(rows)
        boundary_edges = np.concatenate(
            [
                np.column_stack([bottom[:-1], bottom[1:]]),
                np.column_stack([bottom[:-1] + rows - 1, bottom[1:] + rows - 1]),
                np.column_stack([left[:-1], left[1:]]),
                np.column_stack([left[:-1] + bottom[-1], left[1:] + bottom[-1]]),
            ]
        )
        return DualMesh.from_mesh(
            TriangleMesh(
                points=points, triangles=triangles, boundary_edges=boundary_edges
            )
        )

    @staticmethod
    def _condition_estimate(matrix: scipy.sparse.csc_array) -> float:
        """
        Estimate the condition number of a symmetric operator in the maximum norm.

        The norm of the operator is exact. The norm of its inverse is the estimate of
        Higham and Tisseur, computed from solves with an LU factorisation: a lower
        bound, whose random starting vectors may change it from run to run. The
        maximum norm of a symmetric operator is its 1-norm.

        :param matrix: The operator, symmetric and nonsingular.
        :returns: The estimate, at most the condition number.
        """
        factors = scipy.sparse.linalg.splu(matrix)
        # The matrix is symmetric, so one solve serves for it and for its transpose.
        inverse = scipy.sparse.linalg.LinearOperator(
            shape=matrix.shape,
            dtype=np.float64,
            matvec=factors.solve,
            rmatvec=factors.solve,
            matmat=factors.solve,
            rmatmat=factors.solve,
        )
        return float(
            scipy.sparse.linalg.norm(matrix, 1)
            * scipy.sparse.linalg.onenormest(inverse)
        )
