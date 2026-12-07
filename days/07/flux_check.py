import logging
import math
from dataclasses import dataclass
from typing import ClassVar

import dolfinx.fem
import numpy as np
import ufl
from numpy.typing import NDArray

from flux_solution import FluxSolution

logger = logging.getLogger(__name__)
"""The logger of this module."""


@dataclass(frozen=True, slots=True, kw_only=True)
# housestyle: ignore[dataclass-unvalidated] the one field is a solution, whose own
# constructor in ``FluxSolution.solve`` is what makes it legal
class FluxCheck:
    """
    The checks that the mixed solution conserves heat and that the source is the flame.

    Three claims are tested, each against an allowed value built from the rounding of
    double precision; the docstrings of the constants and of the ``_allowed_*``
    methods say which steps are derived and which are heuristics. The cell defect and
    the outflux are in heat per unit time, since ``f`` is a heat source per unit area;
    the flame area is in area, the same number as the heat because ``SOURCE`` is 1.

    Cell defect. For lowest-order Raviart-Thomas flux and piecewise constant
    temperature, the second block row of the system says ``int_K div sigma_h = int_K
    f`` for every cell ``K``. The largest violation over all cells is what an exact
    solve leaves at zero.

    Flame area. The cells tagged as flame fill the flame polygon, whose vertices are
    mesh vertices, so their total area is that of ``Candle.flame()``.

    Outflux. ``sigma_h`` has continuous normal component, so the cell integrals of
    ``div sigma_h`` add up to the flux through the outer boundary, and that equals
    ``SOURCE`` times the flame area. Its allowed value is the worst-case sum of the
    cell defects plus the allowed flame area error, a loose bound.
    """

    LU_RESIDUAL_FACTOR: ClassVar[float] = 3.0
    """
    The 3 in the cell defect bound ``3 * n * eps * scale``, ``n`` the unknowns. The LU
    residual is below ``gamma_3n |L||U|`` (Higham, Accuracy and Stability of Numerical
    Algorithms, 2nd ed., Thm 9.4), ``gamma_3n = 3nu/(1-3nu) <= 3 n eps`` for
    ``eps = 2u`` and ``3nu <= 1/2``. Row terms for ``|L||U|`` are a heuristic.
    """

    NODE_SHIFT_EPS: ClassVar[float] = 4.0
    """
    The shift of a mesh vertex off its polygon edge, in multiples of ``eps`` times its
    coordinate. gmsh puts a vertex on a straight edge by one affine evaluation, then
    stores it: two roundings and one more, with one to spare. A heuristic.
    """

    EPS: ClassVar[float] = float(np.finfo(np.float64).eps)
    """The machine epsilon of double precision: the gap from 1 to the next number."""

    solution: FluxSolution
    """The solution to check."""

    def verify(self) -> None:
        """
        Check the three claims and refuse the solution if one fails.

        A value that is not a number fails: every comparison with NaN is false, so the
        tests are written ``measured <= allowed`` and refuse its negation. A bound
        that is infinite fails too, since an infinite value would pass it.

        :raises RuntimeError: If the largest cell defect, the error of the area of the
            flame cells, or the error of the outflux is above its allowed value. The
            message names the check, the measured value and the allowed one.
        """
        domain = self.solution.domain
        mesh = domain.mesh
        defect, flux_scale, source_scale = self._cell_scales()
        allowed_defect = self._allowed_defect(flux_scale + source_scale)
        self._require("largest cell defect", defect, allowed_defect)

        flame_cells = int(np.count_nonzero(domain.cell_tags.values == domain.FLAME_TAG))
        exact_area = domain.flame.polygon.area
        allowed_area = self._allowed_area(flame_cells)
        self._require(
            "flame area error", abs(self._flame_area() - exact_area), allowed_area
        )

        n_cells = mesh.topology.index_map(mesh.topology.dim).size_local
        outflux = dolfinx.fem.assemble_scalar(
            dolfinx.fem.form(
                ufl.inner(self.solution.sigma, ufl.FacetNormal(mesh)) * ufl.ds
            )
        )
        self._require(
            "outflux error",
            abs(float(outflux) - FluxSolution.SOURCE * exact_area),
            n_cells * allowed_defect + abs(FluxSolution.SOURCE) * allowed_area,
        )

    def _cell_scales(self) -> tuple[float, float, float]:
        """
        Measure the largest cell defect and the two magnitudes that scale its rounding.

        The terms of the cell sum ``int_K div sigma_h = sum of fluxes through the
        edges`` are the edge fluxes, so the sum of their magnitudes is the scale of its
        rounding, and ``int_K |f|`` is the scale of the right side.

        :returns: The largest ``|int_K div sigma_h - int_K f|``, the largest sum over
            the edges of a cell of ``int_e |sigma_h . n|``, and the largest
            ``int_K |f|``, over all cells. ``f`` is constant on a cell, so
            ``int_K |f|`` is ``|int_K f|``.
        """
        domain = self.solution.domain
        mesh = domain.mesh
        mesh.topology.create_connectivity(mesh.topology.dim - 1, mesh.topology.dim)
        sigma = self.solution.sigma
        test = ufl.TestFunction(dolfinx.fem.functionspace(mesh, ("DG", 0)))
        normal = ufl.FacetNormal(mesh)
        dx = ufl.Measure("dx", domain=mesh, subdomain_data=domain.cell_tags)

        div_integral = self._assemble(ufl.div(sigma) * test * ufl.dx)
        source_integral = self._assemble(
            FluxSolution.SOURCE * test * dx(domain.FLAME_TAG)
        )
        flux_magnitude = self._assemble(
            abs(ufl.inner(sigma, normal)) * test * ufl.ds
        ) + self._assemble(
            (
                abs(ufl.inner(sigma("+"), normal("+"))) * test("+")
                + abs(ufl.inner(sigma("-"), normal("-"))) * test("-")
            )
            * ufl.dS
        )
        return (
            float(np.max(np.abs(div_integral - source_integral))),
            float(np.max(flux_magnitude)),
            float(np.max(np.abs(source_integral))),
        )

    def _allowed_defect(self, scale: float) -> float:
        """
        Return the cell defect that the rounding of the solve may leave.

        An LU solve of ``n`` unknowns leaves a residual below ``gamma_3n |L| |U| |x|``,
        ``gamma_3n`` at most ``3 n eps``. The residual of the second block row of one
        cell is that cell's defect; the magnitudes of its terms, the edge fluxes and
        the source, stand in for ``|L| |U| |x|``. A heuristic, and incomplete: fill-in,
        the temperature block, the rounding of the assembly and of this check, and the
        pivoting of the solver are not in it. The factor ``n`` is hoped to keep it safe.

        :param scale: The largest sum of edge-flux magnitudes of a cell plus the
            largest ``int_K |f|``.
        :returns: The allowed largest cell defect.
        """
        return self.LU_RESIDUAL_FACTOR * self.solution.n_dofs * self.EPS * scale

    def _allowed_area(self, flame_cells: int) -> float:
        """
        Return the rounding by which the area of the flame cells may miss the polygon's.

        Three sources add. The sum of ``flame_cells`` positive areas has the error
        ``flame_cells * eps * area`` (Higham, eq. 4.4, ``(n-1) u sum |terms| + O(u^2)``,
        taken as ``n eps sum |terms|``); that term is taken to cover the rounding in
        each cell's own area too, a heuristic.
        The shoelace sum that gives the polygon's area adds one product of coordinates,
        at most the squared largest coordinate in magnitude, per vertex. Moving each
        boundary vertex by ``NODE_SHIFT_EPS * eps`` times that coordinate, along the
        normal, changes the area by that times the perimeter.

        :param flame_cells: The number of cells tagged as flame.
        :returns: The allowed absolute difference.
        """
        polygon = self.solution.domain.flame.polygon
        largest = float(np.max(np.abs(polygon.bounds)))
        vertices = len(polygon.exterior.coords) - 1
        return self.EPS * (
            flame_cells * polygon.area
            + vertices * largest**2
            + self.NODE_SHIFT_EPS * polygon.length * largest
        )

    def _flame_area(self) -> float:
        """
        Add up the areas of the cells tagged as flame.

        :returns: The area.
        """
        domain = self.solution.domain
        dx = ufl.Measure("dx", domain=domain.mesh, subdomain_data=domain.cell_tags)
        form = dolfinx.fem.form(1.0 * dx(domain.FLAME_TAG))
        return float(dolfinx.fem.assemble_scalar(form))

    @staticmethod
    def _assemble(expression: ufl.Form) -> NDArray[np.float64]:
        """
        Assemble a linear form with a piecewise constant test function.

        :param expression: The linear form.
        :returns: The vector, one entry for each cell.
        """
        return dolfinx.fem.assemble_vector(dolfinx.fem.form(expression)).array

    @staticmethod
    def _require(name: str, measured: float, allowed: float) -> None:
        """
        Refuse a quantity that is above its bound or not a number.

        :param name: What was checked, for the message.
        :param measured: The value found.
        :param allowed: The bound.
        :raises RuntimeError: If the value is above the bound, or either is not a
            finite number.
        """
        logger.info("%s is %.3e, allowed %.3e", name, measured, allowed)
        if not (math.isfinite(allowed) and measured <= allowed):
            raise RuntimeError(
                f"{name} is {measured:.3e}, above the allowed {allowed:.3e}"
            )
