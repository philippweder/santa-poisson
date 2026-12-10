from dataclasses import dataclass
from typing import ClassVar, Self

import dolfinx.fem
import dolfinx.geometry
import numpy as np
import scipy.sparse
import ufl
from numpy.typing import NDArray
from petsc4py import PETSc
from tigarx.LocalAssembly import assemble_matrix, assemble_vector
from tigarx.LocalSpline import LocallyConstructedSpline
from tigarx.NURBS import NURBSControlMesh

from annulus import Annulus


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
# housestyle: ignore[dataclass-unvalidated] any spline built by ``on`` is legal
class IsogeometricSolver:
    """
    Solve ``Δu = 0`` on an ``Annulus`` in its own rational quadratic NURBS space.

    The unknown is ``u = (Σ d_i N_i) / W``, with ``N_i`` the quadratic B-splines of
    the surface, ``W = Σ w_i N_i`` its weight function and ``d_i = w_i c_i`` the
    weighted control values, which are what the solver returns. The rational basis
    ``R_i = w_i N_i / W`` has ``Σ R_i = 1``, so ``d_i = w_i`` is the constant 1.

    Exact geometry. tIGArx 0.2 builds the physical map of a NURBS surface by dividing
    the homogeneous control coordinates by the weights at the nodes of its Lagrange
    element and then sets the weight function to 1. That replaces the rational map
    by its quadratic nodal interpolant, and the annulus is then only approximated: the
    area of the discrete annulus differs from ``π (r_o² - r_i²)`` by an amount that
    falls with the element size and does not change with the quadrature degree.
    ``on`` instead stores the homogeneous coordinates and the weights, which is what
    ``rationalize`` of tIGArx divides by, so the map is the quotient
    ``F = (Σ w_i P_i N_i) / W`` of two piecewise quadratics that the Lagrange element
    holds exactly, and this is the exact rational map. The integrals are then of
    rational functions, which the quadrature of degree ``QUADRATURE_DEGREE`` does not
    integrate exactly; the error falls fast with the degree, and raising the degree
    leaves the relative L² errors of the convergence study unchanged to the digits
    that the checks of this day use (observed, not proved).

    Boundary data. A control value is not a point value, so boundary values are not
    set to the values of the datum at control points. Each boundary control value
    that carries data is the one of the L² projection of an extension ``g`` of the
    datum onto the rational space, as ``environments/smoke/iga_exact.py`` does. The
    weak (Nitsche) route is not used, since the local extraction of tIGArx assembles
    cell integrals only. The closed annulus is one patch whose two seam edges carry
    independent degrees of freedom, because tIGArx takes open knot vectors only.

    Precision contract: float64 throughout. The assembly kernels of tIGArx are
    compiled with fast-math, so a result is reproducible within a tolerance and not
    to the last bit. Both solves are direct: PETSc ``preonly`` with LU from MUMPS.
    """

    QUADRATURE_DEGREE: ClassVar[int] = 8
    """
    The degree of the quadrature of every integral.

    Chosen, not derived: the integrands are rational, so no degree integrates them
    exactly; a higher degree changed no error of this day visibly, when tried.
    """

    @dataclass(frozen=True, slots=True, kw_only=True, eq=False)
    class Solution:
        """The result of one solve."""

        function: dolfinx.fem.Function
        """The weighted solution ``Σ d_i N_i``; divide by the weight function."""

        matrix: scipy.sparse.csr_matrix
        """
        The matrix that was factorised.

        Its boundary rows and columns are the identity's, so it is symmetric; that it
        is positive definite is argued in ``SanityCheck.check_exactness``.
        """

    spline: LocallyConstructedSpline
    """The spline with the exact rational map in its UFL symbols."""

    @classmethod
    def on(cls, annulus: Annulus) -> Self:
        """
        Return the solver on the NURBS surface of ``annulus``.

        :param annulus: The annulus, with its element counts.
        :returns: The solver, whose map is the exact rational one.
        """
        spline = LocallyConstructedSpline.get_from_mesh_and_init(
            NURBSControlMesh(annulus.nurbs()),
            quad_degree=cls.QUADRATURE_DEGREE,
            dofs_per_cp=1,
        )
        homogeneous = spline.extract_values_to_fe_cps(spline.control_points)
        size = spline.control_point_funcs[0].x.index_map.size_local
        for index, function in enumerate(spline.control_point_funcs):
            function.x.array[:size] = homogeneous[:, index]
        spline.init_ufl_symbols()
        return cls(spline=spline)

    @property
    def coordinates(self) -> ufl.core.expr.Expr:
        """The physical coordinates ``(x, y, 0)`` as a UFL vector on the surface."""
        return self.spline.get_fe_coordinates()

    @property
    def weights(self) -> NDArray[np.float64]:
        """The weights ``w_i`` of the control net of the surface."""
        return np.asarray(self.spline.control_points[:, -1], dtype=np.float64)

    def solve_garland(self, extension: ufl.core.expr.Expr) -> Solution:
        """
        Solve with the datum on the outer circle and zero on the inner circle and seam.

        :param extension: A UFL expression ``g`` that equals the datum on the outer
            circle and vanishes on the inner circle and on the seam; its projection
            gives the control values of the outer circle.
        :returns: The solution and the matrix that was factorised.
        """
        zero = np.concatenate([self._side(1, 0), self._side(0, 0), self._side(0, 1)])
        return self._solve(extension, zero=np.unique(zero).astype(np.int32))

    def solve_projected(self, extension: ufl.core.expr.Expr) -> Solution:
        """
        Solve with every boundary control value taken from the projection of the datum.

        :param extension: A UFL expression ``g`` that equals the datum on the whole
            boundary.
        :returns: The solution and the matrix that was factorised.
        """
        return self._solve(extension, zero=np.array([], dtype=np.int32))

    def rational(self, weighted: dolfinx.fem.Function) -> ufl.core.expr.Expr:
        """
        Divide the numerator of the solution by the weight function.

        :param weighted: The weighted solution ``Σ d_i N_i``.
        :returns: The quotient ``u`` as a UFL expression.
        """
        return self.spline.rationalize(weighted)

    def node_values(self, weighted: dolfinx.fem.Function) -> NDArray[np.float64]:
        """
        Return ``u`` at every node of the Lagrange element of the surface.

        The numerator and the weight function are both piecewise quadratic and share
        their nodes, so they are equal everywhere on an element exactly when they are
        equal at its nodes.

        :param weighted: The weighted solution ``Σ d_i N_i``.
        :returns: The quotient of its values and those of the weight function.
        """
        weight = self.spline.control_point_funcs[-1]
        size = weight.x.index_map.size_local
        return weighted.x.array[:size] / weight.x.array[:size]

    def l2_norm(self, expression: ufl.core.expr.Expr) -> float:
        """
        Integrate the square of ``expression`` over the surface and take the root.

        :param expression: A scalar UFL expression.
        :returns: The L² norm over the physical annulus.
        """
        form = dolfinx.fem.form(ufl.inner(expression, expression) * self.spline.dx)
        return float(np.sqrt(dolfinx.fem.assemble_scalar(form)))

    def evaluate(
        self, weighted: dolfinx.fem.Function, points: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """
        Evaluate ``u`` at given places of the parameter square.

        :param weighted: The weighted solution ``Σ d_i N_i``.
        :param points: The places ``(s, t)``, shape ``(n, 2)``.
        :returns: The values of ``u`` there, shape ``(n,)``.
        :raises RuntimeError: If a place lies in no element.
        """
        padded = np.zeros((points.shape[0], 3))
        padded[:, :2] = points
        mesh = self.spline.mesh
        tree = dolfinx.geometry.bb_tree(mesh, mesh.topology.dim)
        candidates = dolfinx.geometry.compute_collisions_points(tree, padded)
        colliding = dolfinx.geometry.compute_colliding_cells(mesh, candidates, padded)
        cells = np.empty(padded.shape[0], dtype=np.int32)
        for index in range(padded.shape[0]):
            links = colliding.links(index)
            if links.size == 0:
                raise RuntimeError(f"the point {points[index]} lies in no cell")
            cells[index] = links[0]
        weight = self.spline.control_point_funcs[-1]
        return weighted.eval(padded, cells).ravel() / weight.eval(padded, cells).ravel()

    def _side(self, axis: int, end: int) -> NDArray[np.int32]:
        """
        Return the degrees of freedom of one edge of the parameter square.

        :param axis: The parametric direction that the edge is perpendicular to.
        :param end: 0 for the low end of that direction, 1 for the high end.
        :returns: The degrees of freedom of the control points on that edge.
        """
        basis = self.spline.spline_mesh.getScalarSpline()
        return np.asarray(basis.getSideDofs(axis, end), dtype=np.int32)

    def _solve(
        self, extension: ufl.core.expr.Expr, *, zero: NDArray[np.int32]
    ) -> Solution:
        """
        Project ``extension``, fix the boundary control values and solve.

        :param extension: The UFL expression whose projection supplies the data.
        :param zero: The boundary degrees of freedom whose value is set to 0 instead.
        :returns: The solution and the matrix that was factorised.
        :raises RuntimeError: If a direct solve does not converge.
        """
        basis = self.spline.spline_mesh.getScalarSpline()
        trial = self.rational(ufl.TrialFunction(self.spline.V))
        test = self.rational(ufl.TestFunction(self.spline.V))
        dx = self.spline.dx

        mass = assemble_matrix(dolfinx.fem.form(ufl.inner(trial, test) * dx), basis)
        moment = assemble_vector(
            dolfinx.fem.form(ufl.inner(extension, test) * dx), basis
        )
        values = self._direct_solve(mass, moment)
        values.setValues(zero, np.zeros(zero.size))
        values.assemble()

        stiffness = assemble_matrix(
            dolfinx.fem.form(
                ufl.inner(self.spline.grad(trial), self.spline.grad(test)) * dx
            ),
            basis,
        )
        boundary = np.unique(
            np.concatenate([self._side(axis, end) for axis in (0, 1) for end in (0, 1)])
        ).astype(np.int32)
        load = stiffness.createVecRight()
        load.set(0.0)
        # Fix the boundary control values and move their share of the matrix to
        # the load.
        stiffness.zeroRowsColumns(boundary, 1.0, x=values, b=load)
        control_values = self._direct_solve(stiffness, load)

        function = dolfinx.fem.Function(self.spline.V)
        self.spline.extract_cp_solution_to_fe(control_values, function)
        indptr, indices, data = stiffness.getValuesCSR()
        matrix = scipy.sparse.csr_matrix(
            (data, indices, indptr), shape=stiffness.getSize()
        )
        return self.Solution(function=function, matrix=matrix)

    @staticmethod
    def _direct_solve(matrix: PETSc.Mat, rhs: PETSc.Vec) -> PETSc.Vec:
        """
        Solve ``matrix x = rhs`` by PETSc ``preonly`` with LU from MUMPS.

        :param matrix: The assembled system matrix.
        :param rhs: The right-hand side.
        :returns: The solution.
        :raises RuntimeError: If the solve does not converge.
        """
        ksp = PETSc.KSP().create(matrix.getComm())
        ksp.setOperators(matrix)
        ksp.setType("preonly")
        ksp.getPC().setType("lu")
        ksp.getPC().setFactorSolverType("mumps")
        solution = matrix.createVecRight()
        ksp.solve(rhs, solution)
        if ksp.getConvergedReason() <= 0:
            raise RuntimeError(
                f"MUMPS solve diverged: reason {ksp.getConvergedReason()}"
            )
        return solution
