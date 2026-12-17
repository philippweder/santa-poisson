import logging
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from numpy.typing import NDArray

from advent.shapes.shape import Shape
from error_estimator import ErrorEstimator
from garland_source import GarlandSource
from metric_mesher import MetricMesher
from poisson_solution import PoissonSolution

logger = logging.getLogger(__name__)
"""The logger of this module."""


@dataclass(frozen=True, slots=True, kw_only=True)
class AdaptiveLoop:
    """
    Solve, estimate the error, remesh, and repeat until the estimate fits a tolerance.

    The adaptive algorithm of Théophile Boinnard. At each node the sizes of the
    triangles around it are kept, enlarged or reduced by ``STRETCH``, separately in the
    two directions, so that every node ends with a like share of the error. The long
    side of the new triangles lies across the direction in which the gradient of the
    error is largest.
    """

    BAND: ClassVar[float] = 0.25
    """The estimate is accepted within this fraction of the tolerance."""

    STRETCH: ClassVar[float] = 1.5
    """The factor by which one round changes a size, a heuristic of the algorithm."""

    INITIAL_SIZE: ClassVar[float] = 0.03
    """The edge length of the first, uniform mesh; the tree is 1 high."""

    MIN_ROUNDS: ClassVar[int] = 12
    """The remeshings done at least: the triangles still turn once the size is right."""

    MAX_ROUNDS: ClassVar[int] = 30
    """The remeshings after which the loop gives up, with an error."""

    MIN_SIZE: ClassVar[float] = 1e-4
    """The smallest size asked of the mesher, well below what the tolerances need."""

    MAX_SIZE: ClassVar[float] = 0.3
    """The largest size asked of the mesher, about the width of a tier."""

    shape: Shape
    """The domain."""

    source: GarlandSource
    """The heat source."""

    tolerance: float
    """The wanted relative error in the energy norm, as estimated."""

    def __post_init__(self) -> None:
        """
        Refuse a tolerance that is not a fraction.

        :raises ValueError: If ``tolerance`` is not in (0, 1).
        """
        if not 0.0 < self.tolerance < 1.0:
            raise ValueError(f"tolerance must be in (0, 1), got {self.tolerance}")

    def run(self) -> PoissonSolution:
        """
        Adapt the mesh to the solution.

        :returns: The solution on the last mesh.
        :raises RuntimeError: If the estimate does not fit the tolerance after
            ``MAX_ROUNDS`` remeshings.
        """
        mesher = MetricMesher(shape=self.shape)
        mesh = self.shape.mesh(size=self.INITIAL_SIZE)
        for done in range(self.MAX_ROUNDS + 1):
            solution = PoissonSolution.solve(
                mesh, source=self.source, boundary_value=lambda x: np.zeros_like(x[0])
            )
            estimate = ErrorEstimator.of(solution)
            error = estimate.relative_error
            logger.info(
                "round %d: %d nodes, estimated relative error %.4f, longest triangle "
                "%.1f times its width",
                done,
                solution.values.size,
                error,
                float(np.max(estimate.sizes[:, 0] / estimate.sizes[:, 1])),
            )
            fits = abs(error - self.tolerance) <= self.BAND * self.tolerance
            if fits and done >= self.MIN_ROUNDS:
                return solution
            mesh = mesher.mesh(
                points=solution.points,
                triangles=solution.triangles,
                metric=self._metric(solution, estimate),
            )
        raise RuntimeError(
            f"the estimated relative error {error:.3e} is not within "
            f"{self.BAND:.0%} of the tolerance {self.tolerance:.3e} after "
            f"{self.MAX_ROUNDS} remeshings"
        )

    def _metric(
        self, solution: PoissonSolution, estimate: ErrorEstimator
    ) -> NDArray[np.float64]:
        """
        Compute the metric of the next mesh at the nodes of the present one.

        :param solution: The present solution.
        :param estimate: Its error estimate.
        :returns: The metric, shape ``(n, 2, 2)``.
        """
        cells, count = solution.triangles, solution.values.size
        both = np.stack(
            [self._around(cells, estimate.directional[:, i]) for i in range(2)], axis=-1
        )
        # The share of the tolerance of one node and direction. The fraction corrects
        # for `total` being the Euclidean norm of the two directions, not their sum; the
        # 3 is the number of nodes that count each triangle, the 2 that of directions.
        fraction = np.sum(both, axis=-1) / self._around(cells, estimate.total)
        allowed = (
            np.sqrt(3.0 * fraction / (2.0 * count))
            * self.tolerance
            * estimate.energy_norm
        )[:, None]
        measured = np.sqrt(both)

        neighbours = self._around(cells, np.ones(cells.shape[0]))
        sizes = np.stack(
            [self._around(cells, estimate.sizes[:, i]) / neighbours for i in range(2)],
            axis=-1,
        )
        sizes *= ErrorEstimator.REFERENCE_EDGE
        sizes[measured < (1.0 - self.BAND) * allowed] *= self.STRETCH
        sizes[measured > (1.0 + self.BAND) * allowed] /= self.STRETCH
        sizes = np.clip(sizes, self.MIN_SIZE, self.MAX_SIZE)

        spread = np.stack(
            [
                self._around(cells, entry)
                for entry in estimate.gradient_error.reshape(-1, 4).T
            ],
            axis=-1,
        ).reshape(-1, 2, 2)
        # eigh sorts upwards: the first eigenvector is the direction in which the
        # gradient of the error is smallest, and gets the long size.
        _, directions = np.linalg.eigh(spread)
        return np.einsum("nai,ni,nbi->nab", directions, 1.0 / sizes**2, directions)

    @staticmethod
    def _around(
        cells: NDArray[np.int64], values: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """
        Sum over the triangles around each node.

        :param cells: The nodes of each triangle, shape ``(m, 3)``.
        :param values: One value per triangle, shape ``(m,)``.
        :returns: The sums, one per node.
        """
        return np.bincount(cells.ravel(), np.repeat(values, 3))
