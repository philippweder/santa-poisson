from dataclasses import dataclass

import numpy as np
import scipy.sparse
from gridlod import coef, fem, interp, lod, pglod, world
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True, kw_only=True)
class LodSolver:
    """
    Localised orthogonal decomposition as gridlod implements it, Petrov-Galerkin form.

    The grids are those of gridlod: ``N_H`` by ``N_H`` coarse squares of the unit
    square, each cut into ``n_f`` by ``n_f`` fine squares, Q1 elements, a coefficient
    that is constant on each fine cell. The interpolation is the L2 projection onto
    the coarse Q1 functions of each coarse cell, averaged at the nodes
    (``interp.L2ProjectionPatchMatrix``). For each coarse cell ``T`` and each of its
    four hat functions ``λ_i`` the element corrector ``Q_{k,T} λ_i`` lives on the
    patch of ``T`` with ``k`` layers of coarse cells around it. It vanishes on the
    boundary of the patch, is in the kernel of the interpolation, and solves
    ``a_patch(Q_{k,T} λ_i, w) = a_T(λ_i, w)`` for every such ``w``. The corrected
    basis is ``φ̃_j = λ_j - Q_k λ_j`` with ``Q_k = Σ_T Q_{k,T}``. The coarse system is
    ``K_ij = ∫ a ∇φ̃_j·∇λ_i`` and ``F_i = ∫ f λ_i`` for the interior nodes, with
    ``u = 0`` on the boundary, and the LOD solution is ``Σ_j U_j φ̃_j`` on the fine grid.
    """

    coarse_cells: int
    """The number of coarse cells along a side of the square, ``N_H``."""

    fine_per_coarse: int
    """The number of fine cells along a side of a coarse cell, ``n_f``."""

    layers: int
    """The number of layers of coarse cells in a patch, ``k``."""

    def __post_init__(self) -> None:
        """
        Refuse a grid without cells and fewer than one layer.

        :raises ValueError: If ``coarse_cells`` or ``fine_per_coarse`` is below 1, or
            ``layers`` is below 1.
        """
        if self.coarse_cells < 1 or self.fine_per_coarse < 1:
            raise ValueError(
                "coarse_cells and fine_per_coarse must be at least 1, got "
                f"{self.coarse_cells} and {self.fine_per_coarse}"
            )
        if self.layers < 1:
            raise ValueError(f"layers must be at least 1, got {self.layers}")

    @dataclass(frozen=True, slots=True, kw_only=True, eq=False)
    class Solution:
        """What one solve produces, kept so that the checks can look at all of it."""

        correctors: tuple[list[NDArray[np.float64]], ...]
        """
        The four element correctors ``Q_{k,T} λ_i`` of each cell, on the patch of the
        cell, in the order of the hats ``(0, 0), (1, 0), (0, 1), (1, 1)``.
        """

        coarse_values: NDArray[np.float64]
        """The coefficients ``U``, 0 at the boundary nodes."""

        basis: scipy.sparse.csc_matrix
        """The corrected basis ``φ̃_j`` as columns of fine nodal values."""

        values: NDArray[np.float64]
        """The LOD solution ``Σ_j U_j φ̃_j`` at the fine nodes."""

    def solve(
        self, *, coefficient: NDArray[np.float64], source: NDArray[np.float64]
    ) -> Solution:
        """
        Compute the correctors, the corrected basis and the LOD solution.

        :param coefficient: The value of ``a`` on each fine cell, the first axis
            fastest.
        :param source: The nodal values of ``f`` on the fine grid, the first axis
            fastest.
        :returns: The solution with the correctors and matrices that made it.
        """
        domain = world.World(
            np.array([self.coarse_cells] * 2, dtype=np.int64),
            np.array([self.fine_per_coarse] * 2, dtype=np.int64),
        )
        patches: list[world.Patch] = []
        correctors: list[list[NDArray[np.float64]]] = []
        local_stiffness: list[NDArray[np.float64]] = []
        for element in range(domain.NtCoarse):
            patch = world.Patch(domain, self.layers, element)
            interpolation = interp.L2ProjectionPatchMatrix(patch)
            patch_coefficient = coef.localizeCoefficient(patch, coefficient)
            element_correctors = lod.computeBasisCorrectors(
                patch, interpolation, patch_coefficient
            )
            quantities = lod.computeBasisCoarseQuantities(
                patch, element_correctors, patch_coefficient
            )
            patches.append(patch)
            correctors.append(element_correctors)
            local_stiffness.append(quantities.Kmsij)

        stiffness = pglod.assembleMsStiffnessMatrix(domain, patches, local_stiffness)
        hats = fem.assembleProlongationMatrix(
            domain.NWorldCoarse, domain.NCoarseElement
        )
        mass = fem.assemblePatchMatrix(domain.NWorldFine, domain.MLocFine)
        load = hats.T @ (mass @ source)
        coarse_values, _ = pglod.solve(
            domain, stiffness, load, domain.boundaryConditions
        )
        basis = hats - pglod.assembleBasisCorrectors(domain, patches, correctors)
        return self.Solution(
            correctors=tuple(correctors),
            coarse_values=coarse_values,
            basis=basis,
            values=basis @ coarse_values,
        )
