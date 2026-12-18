from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from msfem_solver import MsfemSolver
from multiscale_mesh import MultiscaleMesh


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ImposedConditionsCheck:
    """
    The conditions the solver imposes: ``u_H = 0`` on the boundary, and the hats.

    The solver fixes the coarse vertices on the boundary of the unit square at 0 and
    gives each local problem the linear hat function as boundary data. Both are
    measured here on the glued result. First, ``u_H`` at every fine node on the
    boundary of the unit square. Second, ``φ_i`` at every fine node on a coarse edge,
    against the hat of the coarse vertex ``i`` that the check computes from the
    positions of the nodes, with its own formula: the ratio of the signed areas of the
    triangles of the node and two corners (Cramer's rule), in integer arithmetic
    on the fine lattice. The solver instead takes the hats from a case table by
    triangle, so a wrong table, a wrong gluing or a hat swapped with another fails
    this one at the latest; a wrong set of hats that is still conforming, sums to 1
    and solves the local equations fails only this one.

    Both measured values are exactly zero for a right solver, and the allowed values
    are of the size of a rounding of the guarded quantity, so below ``1e-4`` of it for
    every parameter. The boundary check refuses a solution that is zero, since an
    allowed value of 0 would then pass the zero function. A NaN fails either check.
    """

    @dataclass(frozen=True, slots=True, kw_only=True)
    class Result:
        """The outcome of the checks of the imposed conditions."""

        boundary: float
        """The largest ``|u_H|`` at a fine node on the boundary of the unit square."""

        boundary_allowed: float
        """The allowed value of ``boundary``."""

        hats: float
        """The largest ``|φ_i - hat_i|`` at a fine node on a coarse edge."""

        hats_allowed: float
        """The allowed value of ``hats``."""

    def verify(self, *, mesh: MultiscaleMesh, result: MsfemSolver.Result) -> Result:
        """
        Measure ``u_H`` on the boundary and the basis functions on the coarse edges.

        The solution at a node on the boundary is a combination ``(1 - t) U_a + t U_b``
        of the two coarse vertices of its edge, and the other basis functions are 0
        there. The solver sets those unknowns to 0 and the hats are exactly 0 off
        their edges, so the value is 0 exactly. The allowed ``2 ε ‖u_H‖∞`` is a
        heuristic of one rounding for each of the two terms, at the scale of the
        solution: it admits a solver whose boundary unknowns come out of arithmetic.

        The hat of a coarse vertex at a fine node is an integer over ``r``: in the
        solver from a case table, here by Cramer's rule. Both are then
        the correctly rounded value of the same rational number and are equal; the
        allowed ``ε`` is the one rounding of a quotient that two spellings of it may
        differ by.

        :param mesh: The meshes of the unit square.
        :param result: The outcome of the solver.
        :returns: The measured and the allowed values of both conditions.
        :raises RuntimeError: If ``u_H`` is zero everywhere, if ``u_H`` on the
            boundary or a basis function on a coarse edge is above its allowed value,
            or either is NaN.
        """
        solution = result.solution
        size = float(np.max(np.abs(solution)))
        if not size > 0.0:
            raise RuntimeError(
                "imposed conditions check failed: the solution is zero or NaN, so "
                "the condition u_H = 0 at the boundary would hold for any solver"
            )
        boundary = float(np.max(np.abs(solution[mesh.boundary_nodes])))
        boundary_allowed = 2.0 * MsfemSolver.EPSILON * size
        # Written as a negation, so that a NaN value fails too.
        if not boundary <= boundary_allowed:
            raise RuntimeError(
                f"imposed conditions check failed: u_H is {boundary:.3e} at the "
                f"boundary of the unit square, and only {boundary_allowed:.3e} is "
                "allowed"
            )

        hats = self._hat_error(mesh, result)
        hats_allowed = MsfemSolver.EPSILON
        if not hats <= hats_allowed:
            raise RuntimeError(
                f"imposed conditions check failed: a basis function differs by "
                f"{hats:.3e} from its hat function on a coarse edge, and only "
                f"{hats_allowed:.3e} is allowed"
            )
        return self.Result(
            boundary=boundary,
            boundary_allowed=boundary_allowed,
            hats=hats,
            hats_allowed=hats_allowed,
        )

    def _hat_error(self, mesh: MultiscaleMesh, result: MsfemSolver.Result) -> float:
        """
        Return the largest distance of a basis function from its hat on coarse edges.

        For each coarse triangle with corners ``V`` and each of its fine nodes ``P``,
        the hat of corner ``l`` is the signed area of ``P`` with the two other
        corners, over that of the triangle, as integers on the fine lattice. A node
        is on an edge of the triangle where one of the three areas is 0. The basis
        functions of the vertices that are not corners of the triangle are 0 there.

        :param mesh: The meshes of the unit square.
        :param result: The outcome of the solver.
        :returns: The largest absolute difference, over all triangles, nodes on their
            edges, and coarse vertices.
        """
        side, ratio = mesh.fine_cells, mesh.refinement
        lattice = np.rint(mesh.coordinates * side).astype(np.int64)
        corners = (
            np.rint(mesh.coarse_coordinates * mesh.coarse_cells).astype(np.int64)
            * ratio
        )

        errors: list[float] = []
        for triangle, vertices in enumerate(mesh.coarse_triangles):
            nodes = mesh.patch(triangle).nodes
            first, second, third = corners[vertices]
            points = lattice[nodes]
            numerators = np.stack(
                [
                    self._area(points, second, third),
                    self._area(first, points, third),
                    self._area(first, second, points),
                ],
                axis=1,
            )
            on_edge = numerators.min(axis=1) == 0
            expected = np.zeros((int(on_edge.sum()), mesh.coarse_node_count))
            expected[:, vertices] = numerators[on_edge] / self._area(
                first, second, third
            )
            found = result.basis[nodes[on_edge]].toarray()
            errors.append(float(np.max(np.abs(found - expected))))
        # Not the builtin max, which skips a NaN: numpy's carries it to the caller.
        return float(np.max(errors))

    @staticmethod
    def _area(
        first: NDArray[np.int64], second: NDArray[np.int64], third: NDArray[np.int64]
    ) -> NDArray[np.int64]:
        """
        Return the signed doubled area of triangles given by their corners.

        :param first: The first corners, shape ``(..., 2)``.
        :param second: The second corners, shape ``(..., 2)``.
        :param third: The third corners, shape ``(..., 2)``.
        :returns: The cross product of ``second - first`` and ``third - first``,
            positive for a triangle whose corners run counter-clockwise; exact for
            lattice coordinates.
        """
        return (second[..., 0] - first[..., 0]) * (third[..., 1] - first[..., 1]) - (
            second[..., 1] - first[..., 1]
        ) * (third[..., 0] - first[..., 0])
