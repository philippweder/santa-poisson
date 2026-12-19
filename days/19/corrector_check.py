import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import scipy.linalg
import scipy.sparse
import scipy.sparse.linalg
from gridlod import interp, world
from numpy.typing import NDArray

from lod_solver import LodSolver
from q1_grid import Q1Grid


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class CorrectorCheck:
    """
    The exactness check: the element correctors solve their defining problem.

    For a coarse cell ``T`` with patch ``U``, a hat ``λ_i`` of ``T`` and
    ``Q = Q_{k,T} λ_i``, the defining problem asks that ``Q`` vanish on the boundary of
    ``U``, that ``I Q = 0`` for the L2-projection interpolation ``I`` of
    ``interp.L2ProjectionPatchMatrix``, and that ``a_U(Q, w) = a_T(λ_i, w)`` for every
    fine Q1 function ``w`` on ``U`` with the same two properties. The check measures
    the first two directly, and the equation as follows. It draws ``SAMPLES`` seeded
    random such ``w`` for each of the four hats of each cell in ``cells``: a Gaussian
    vector on the nodes inside ``U``, projected onto the kernel of ``I`` restricted to
    those nodes by a singular value decomposition, and scaled to the Euclidean norm 1.
    It assembles ``a_U`` and ``a_T`` with ``Q1Grid``, a Q1 assembly of its own, and
    compares the vector ``L`` of the numbers ``w·A_U Q`` with the vector ``R`` of the
    numbers ``w·A_T λ_i`` over all hats and samples of the cell, as ``‖L - R‖ / ‖R‖``.
    The cells are two opposite corners, whose patches the boundary of the square cuts,
    the middle of a side and the middle of the square.

    Flipping the sign of the correctors turns ``L`` into ``-L``, which gives the
    relative difference 2. A wrong equation for the correctors (another patch, another
    interpolation, a missing hat) gives one of the size of the equation. The hats of
    ``T`` are the Q1 hats of the patch grid, so a corrector list in another order than
    gridlod's, ``(0, 0), (1, 0), (0, 1), (1, 1)``, fails too. A partition of unity test
    cannot see any of this: the corrector of a constant is 0 whatever its sign or
    patch. The check does not see the localisation error, which the day does not
    isolate: the error table of the figure holds the total error, which at the default
    parameters the coarse mesh dominates. A wrong corrector in a cell outside ``cells``
    passes the check. The check takes the interpolation from gridlod's own
    ``interp.L2ProjectionPatchMatrix``, the choice that the day states.

    The check can fail on a wrong solver and cannot fail on a right one over every
    parameter ``Parameters`` accepts. The relative difference of a solver that is
    wrong in the equation is of order 1, and ``verify`` refuses an allowed value that
    is not below ``ceiling``. That the allowed value of a right solver stays below
    ``ceiling``, and its difference below the allowed value, was run for the corners
    of the range of ``Parameters``: the contrast 10 and 1000, ``k`` from 1 to 4 and
    the extreme grids. Every other combination was not run.
    """

    HATS: ClassVar[int] = 4
    """The number of hats of a cell, and so of correctors."""

    MIN_COARSE_CELLS: ClassVar[int] = 3
    """The fewest coarse cells along a side: below it two checked cells coincide."""

    SAMPLES: ClassVar[int] = 4
    """The number of random functions ``w`` per hat of a cell; a choice for cost."""

    RESIDUAL_FACTOR: ClassVar[float] = 10.0
    """
    The factor ``c`` in the allowed difference of the equation; a heuristic.

    It stands for the rounded terms in an entry of ``L`` and ``R`` and for the backward
    error of gridlod's Cholesky and Schur solves. ``verify`` derives the rest.
    """

    MEMBERSHIP_FACTOR: ClassVar[float] = 1.0e3
    """
    The factor in the allowed size of the boundary values and of ``I Q``; a heuristic.

    gridlod finds ``I Q = 0`` through the explicit inverse of a small Schur complement,
    which loses a factor of its condition number. ``verify`` gives the scale.
    """

    coarse_cells: int
    """The number of coarse cells along a side of the square, ``N_H``."""

    fine_per_coarse: int
    """The number of fine cells along a side of a coarse cell, ``n_f``."""

    layers: int
    """The number of layers of coarse cells in a patch, ``k``."""

    coefficient: NDArray[np.float64]
    """The value of ``a`` on each fine cell, the first axis fastest."""

    seed: int
    """The seed of the random functions ``w``."""

    ceiling: float
    """The largest allowed relative difference that the check accepts."""

    def __post_init__(self) -> None:
        """
        Refuse a grid that is too small or the wrong size, and a bad ceiling.

        :raises ValueError: If ``coarse_cells`` is below ``MIN_COARSE_CELLS``,
            ``fine_per_coarse`` or ``layers`` is below 1, ``coefficient`` does not have
            one value per fine cell, or ``ceiling`` is not positive and finite.
        """
        if (
            self.coarse_cells < self.MIN_COARSE_CELLS
            or self.fine_per_coarse < 1
            or self.layers < 1
        ):
            raise ValueError(
                f"need coarse_cells >= {self.MIN_COARSE_CELLS}, fine_per_coarse >= 1 "
                f"and layers >= 1, got {self.coarse_cells}, {self.fine_per_coarse} and "
                f"{self.layers}"
            )
        cells = self.coarse_cells * self.fine_per_coarse
        if self.coefficient.shape != (cells * cells,):
            raise ValueError(
                f"coefficient needs {cells * cells} values, got "
                f"{self.coefficient.shape}"
            )
        if not 0.0 < self.ceiling < math.inf:
            raise ValueError(f"ceiling must be positive and finite, got {self.ceiling}")

    @dataclass(frozen=True, slots=True, kw_only=True)
    class Result:
        """The outcome of the corrector check."""

        error: float
        """The largest relative difference ``‖L - R‖ / ‖R‖`` over the cells."""

        allowed: float
        """The allowed difference of the cell where the ratio to it is largest."""

    @property
    def cells(self) -> tuple[tuple[int, int], ...]:
        """The checked cells as ``(i, j)``: two corners, a side and the middle."""
        last = self.coarse_cells - 1
        middle = self.coarse_cells // 2
        return ((0, 0), (last, last), (middle, 0), (middle, middle))

    def verify(self, solution: LodSolver.Solution) -> Result:
        """
        Check the corrector problem on the checked cells.

        With ``‖w‖ = 1`` each entry ``L_ij`` of ``L`` is the product of ``w_j`` with
        the vector ``A_U Q_i``, for gridlod's ``Q_i``. Take the computed ``Q_i`` to
        solve the constrained problem with a backward error ``c ε``; the Schur
        complement route of gridlod also carries the size of its unconstrained solve,
        which can exceed ``‖Q_i‖``, and ``c`` absorbs that. Then for a ``w`` in the
        kernel the multiplier term ``Bᵀ μ`` of the saddle point equation drops out of
        ``w·(A_U Q_i - b_i)``, with ``b_i = A_T λ_i``. What is left is the rounding of
        the solves and of the two products:
        ``|L_ij - R_ij| ≤ c ε (‖A_U‖ ‖Q_i‖ + ‖b_i‖)``, with Euclidean norms and the
        bound ``‖A_U‖₂ ≤ √(‖A_U‖₁ ‖A_U‖∞)`` of the norm of the matrix. Then
        ``‖L - R‖ ≤ c ε s`` with ``s`` the Euclidean norm of the table of those bounds,
        and the allowed relative difference is ``c ε s / ‖R‖``, ``c`` being
        ``RESIDUAL_FACTOR``. It bounds a residual, not an error, so the condition
        number of the patch problem does not enter. The kernel projection makes ``w``
        lie in the kernel up to ``ε`` times its norm; that part is absorbed in ``c``.

        The allowed difference must also be below ``ceiling``: the difference of a
        sign flip is 2, and an allowed value close to it would let the zero corrector
        pass.

        The boundary values of ``Q_i`` are measured against
        ``MEMBERSHIP_FACTOR ε ‖Q_i‖∞`` and ``I Q_i`` against
        ``MEMBERSHIP_FACTOR ε ‖I‖∞ ‖Q_i‖∞``, the size of the rounding of the product
        ``I Q_i``, both with the max norm.

        :param solution: The solution of the picture.
        :returns: The largest relative difference, and its allowed value.
        :raises RuntimeError: If a corrector list does not fit its patch, a corrector
            is nonzero at the boundary of the patch or not in the kernel of ``I``,
            ``R`` is zero or not finite, the allowed difference is not below
            ``ceiling``, or a relative difference is above its allowed value.
        """
        domain = world.World(
            np.array([self.coarse_cells] * 2, dtype=np.int64),
            np.array([self.fine_per_coarse] * 2, dtype=np.int64),
        )
        generator = np.random.default_rng(self.seed)
        worst = self.Result(error=0.0, allowed=math.inf)
        worst_ratio = -1.0
        for column, row in self.cells:
            element = row * self.coarse_cells + column
            error, allowed = self._compare(
                domain=domain,
                element=element,
                correctors=solution.correctors[element],
                generator=generator,
            )
            # Written as a negation, so that a NaN allowed value fails too.
            if not allowed < self.ceiling:
                raise RuntimeError(
                    f"corrector check failed: the allowed difference {allowed:.3e} on "
                    f"cell ({column}, {row}) is not below {self.ceiling:g}, so it "
                    "would let a wrong corrector pass"
                )
            # Written as a negation, so that a NaN difference fails the check.
            if not error <= allowed:
                raise RuntimeError(
                    f"corrector check failed: on cell ({column}, {row}) the relative "
                    f"difference of the two sides of the corrector equation is "
                    f"{error:.3e}, the allowed difference is {allowed:.3e}"
                )
            if error / allowed > worst_ratio:
                worst = self.Result(error=error, allowed=allowed)
                worst_ratio = error / allowed
        return worst

    def _compare(
        self,
        *,
        domain: world.World,
        element: int,
        correctors: list[NDArray[np.float64]],
        generator: np.random.Generator,
    ) -> tuple[float, float]:
        """
        Check the corrector problem on one cell: constraints first, then equation.

        :param domain: The grids.
        :param element: The index of the coarse cell in gridlod's order.
        :param correctors: The four correctors of the cell, on its patch.
        :param generator: The source of the random functions.
        :returns: ``‖L - R‖ / ‖R‖`` and the allowed value ``c ε s / ‖R‖``.
        :raises RuntimeError: If the four ``correctors`` do not fit the patch or break
            its constraints, or ``R`` is zero or not finite.
        """
        patch = world.Patch(domain, self.layers, element)
        per = self.fine_per_coarse
        patch_x, patch_y = (int(n) for n in patch.NPatchCoarse)
        grid = Q1Grid(
            cells_x=patch_x * per,
            cells_y=patch_y * per,
            spacing=1.0 / domain.NWorldFine[0],
        )
        if len(correctors) != self.HATS or any(
            corrector.shape != (grid.nodes,) for corrector in correctors
        ):
            raise RuntimeError(
                f"corrector check failed: cell {element} needs {self.HATS} correctors "
                f"of {grid.nodes} patch nodes"
            )
        inside = self._inside(grid)
        interpolation = interp.L2ProjectionPatchMatrix(patch).tocsr()
        self._require_constraints(
            element=element,
            inside=inside,
            interpolation=interpolation,
            correctors=correctors,
        )

        patch_matrix, cell_matrix = self._forms(patch, grid)
        hats = grid.hats(coarse_x=patch_x, coarse_y=patch_y).tocsc()
        element_x, element_y = (int(i) for i in patch.iElementPatchCoarse)
        corners = [
            (element_y + dy) * (patch_x + 1) + element_x + dx
            for dy in (0, 1)
            for dx in (0, 1)
        ]
        samples = self._kernel_samples(
            grid=grid, inside=inside, interpolation=interpolation, generator=generator
        )

        matrix_norm = math.sqrt(
            scipy.sparse.linalg.norm(patch_matrix, 1)
            * scipy.sparse.linalg.norm(patch_matrix, np.inf)
        )
        left = np.empty((self.HATS, self.SAMPLES))
        right_side = np.empty((self.HATS, self.SAMPLES))
        scales = np.empty(self.HATS)
        for index, corner in enumerate(corners):
            load = cell_matrix @ hats[:, corner].toarray().ravel()
            left[index] = samples @ (patch_matrix @ correctors[index])
            right_side[index] = samples @ load
            scales[index] = matrix_norm * float(
                np.linalg.norm(correctors[index])
            ) + float(np.linalg.norm(load))

        size = float(np.linalg.norm(right_side))
        # Written as a negation, so that a NaN size fails too.
        if not (math.isfinite(size) and size > 0.0):
            raise RuntimeError(
                "corrector check failed: the right side of the corrector equation of "
                f"cell {element} has the size {size}, so there is nothing to compare"
            )
        allowed = (
            self.RESIDUAL_FACTOR
            * float(np.finfo(np.float64).eps)
            * math.sqrt(self.SAMPLES)
            * float(np.linalg.norm(scales))
            / size
        )
        return float(np.linalg.norm(left - right_side)) / size, allowed

    def _forms(
        self, patch: world.Patch, grid: Q1Grid
    ) -> tuple[scipy.sparse.csr_matrix, scipy.sparse.csr_matrix]:
        """
        Assemble ``a_U`` on ``patch`` and ``a_T`` on its cell.

        The form ``a_T`` is that of ``patch`` with the coefficient 0 outside the cell.

        :param patch: The patch of the cell.
        :param grid: The fine grid of ``patch``.
        :returns: The matrices of ``a_U`` and ``a_T``.
        """
        per = self.fine_per_coarse
        world_cells = self.coarse_cells * per
        start_x, start_y = (int(i) * per for i in patch.iPatchWorldCoarse)
        values = self.coefficient.reshape(world_cells, world_cells)[
            start_y : start_y + grid.cells_y, start_x : start_x + grid.cells_x
        ]
        local_x, local_y = (int(i) * per for i in patch.iElementPatchCoarse)
        in_cell = np.zeros_like(values)
        in_cell[local_y : local_y + per, local_x : local_x + per] = 1.0
        return grid.stiffness(values.ravel()), grid.stiffness(
            (values * in_cell).ravel()
        )

    def _require_constraints(
        self,
        *,
        element: int,
        inside: NDArray[np.int64],
        interpolation: scipy.sparse.csr_matrix,
        correctors: list[NDArray[np.float64]],
    ) -> None:
        """
        Require that each corrector vanish on the patch boundary and have ``I Q = 0``.

        :param element: The index of the coarse cell.
        :param inside: The patch nodes that are not on its boundary.
        :param interpolation: The interpolation ``I`` of the patch.
        :param correctors: The four correctors of the cell.
        :raises RuntimeError: If a boundary value or ``I Q`` is above its allowed size.
        """
        eps = float(np.finfo(np.float64).eps)
        reach = float(scipy.sparse.linalg.norm(interpolation, np.inf))
        for index, corrector in enumerate(correctors):
            size = float(np.max(np.abs(corrector)))
            on_boundary = np.delete(corrector, inside)
            boundary = float(np.max(np.abs(on_boundary)))
            kernel = float(np.max(np.abs(interpolation @ corrector)))
            # Written as negations, so that a NaN value fails too.
            if not boundary <= self.MEMBERSHIP_FACTOR * eps * size:
                raise RuntimeError(
                    f"corrector check failed: corrector {index} of cell {element} is "
                    f"{boundary:.3e} at a boundary node of its patch, and its largest "
                    f"value is {size:.3e}"
                )
            if not kernel <= self.MEMBERSHIP_FACTOR * eps * reach * size:
                raise RuntimeError(
                    f"corrector check failed: corrector {index} of cell {element} has "
                    f"an interpolation of size {kernel:.3e}, but must be in its "
                    f"kernel; its largest value is {size:.3e}"
                )

    def _kernel_samples(
        self,
        *,
        grid: Q1Grid,
        inside: NDArray[np.int64],
        interpolation: scipy.sparse.csr_matrix,
        generator: np.random.Generator,
    ) -> NDArray[np.float64]:
        """
        Draw random functions ``w`` that vanish on the patch boundary, ``I w = 0``.

        :param grid: The fine grid of the patch.
        :param inside: The patch nodes that are not on its boundary.
        :param interpolation: The interpolation ``I`` of the patch.
        :param generator: The source of the random numbers.
        :returns: The samples as rows, each of Euclidean norm 1, shape
            ``(SAMPLES, nodes)``.
        """
        restricted = interpolation[:, inside].toarray()
        _, singular, right = scipy.linalg.svd(restricted, full_matrices=False)
        rank = int(
            np.sum(
                singular
                > singular.max() * max(restricted.shape) * np.finfo(np.float64).eps
            )
        )
        rows = right[:rank]
        samples = np.zeros((self.SAMPLES, grid.nodes))
        for sample in samples:
            draw = generator.standard_normal(inside.size)
            draw -= rows.T @ (rows @ draw)
            sample[inside] = draw / np.linalg.norm(draw)
        return samples

    @staticmethod
    def _inside(grid: Q1Grid) -> NDArray[np.int64]:
        """
        Return the nodes of a patch ``grid`` that are not on its boundary.

        :param grid: The grid.
        :returns: Their indices, the first axis fastest.
        """
        index = np.arange(grid.nodes).reshape(grid.cells_y + 1, grid.cells_x + 1)
        return index[1:-1, 1:-1].ravel()
