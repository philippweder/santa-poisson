from dataclasses import dataclass
from typing import ClassVar

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

from advent.shapes.shape import Shape

jax.config.update("jax_enable_x64", True)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class FundamentalSolutions:
    """
    The method of fundamental solutions for the Laplace equation in the plane.

    The approximation is ``u(x) = c_0 + sum_j c_j log|x - y_j|`` over the source points
    ``y_j``. Each term is harmonic away from its source, so ``u`` is harmonic in any
    region that holds no source, and the fit only has to match the boundary data. The
    coefficient vector ``c`` has the length ``N + 1``, the constant ``c_0`` first.

    Precision contract: everything is computed in ``float64`` by JAX, with
    ``jax_enable_x64`` set at the top of this module, and no fast-math flag.

    Rounding of ``evaluate``. Write ``k_0 = 1`` and ``k_j = log r_j`` with
    ``r_j = |x - y_j|``, and ``u`` for the unit roundoff, ``EPSILON / 2``. The two
    differences of the coordinates together change ``r_j`` by at most a relative
    ``u``, to first order, since ``r_j`` is a norm of the pair. The JAX ``hypot`` is
    not a correctly rounded library call: for ``|a| >= |b|`` it computes
    ``a sqrt(1 + (b / a)^2)`` (jax 0.10.2, ``jax/_src/numpy/ufuncs.py``). To first
    order its relative error is at most ``3.25 u``: the quotient ``t = b / a`` has
    ``u``, its square ``t^2 <= 1`` has ``3 u`` in all, which is at most ``1.5 u`` of
    ``1 + t^2``, the sum adds ``u``, the root halves that ``2.5 u`` and adds ``u``, and
    the product adds ``u``. So ``r_j`` has a relative error of at most ``4.25 u``,
    taken as ``5 u``, which is an absolute error of ``5 u`` in ``log r_j``. The library
    ``log`` is taken to be accurate to one unit in the last place, ``2 u`` relative,
    which adds ``2 u |k_j|``. The ``N + 1`` products and the sums of the matrix product
    add at most ``(N + 1) u sum_j |c_j k_j|``, for any order of summation. Joined, the
    error is at most ``u sum_j |c_j| (5 + (N + 3) |k_j|)``, which is below
    ``(N + 5) u sum_j |c_j| (|k_j| + 1)``, the value ``rounding_bound`` returns. Terms
    of order ``u^2`` are dropped, a relative ``N u`` of the bound. The one-ulp accuracy
    of ``log`` is an assumption about the library, as is the correct rounding of the
    division, sum, square root and product inside the compiled ``hypot`` (fusing a
    multiply and an add only lowers the error), not a theorem.
    """

    EPSILON: ClassVar[float] = float(np.finfo(np.float64).eps)
    """The machine epsilon of binary64, ``2^-52``."""

    @dataclass(frozen=True, slots=True, kw_only=True, eq=False)
    class Fit:
        """The outcome of a least squares fit."""

        coefficients: NDArray[np.float64]
        """The coefficients, the constant first, shape ``(N + 1,)``."""

        rank: int
        """The numerical rank of the collocation matrix, which is ``N + 1`` here."""

        condition: float
        """The ratio of the largest to the smallest singular value of the matrix."""

    sources: NDArray[np.float64]
    """The source points ``y_j``, shape ``(N, 2)``."""

    def __post_init__(self) -> None:
        """
        Refuse source points that are not a list of planar points.

        :raises ValueError: If ``sources`` does not have shape ``(N, 2)`` with
            ``N >= 1``.
        """
        shape = self.sources.shape
        if shape[1:] != (Shape.GDIM,) or shape[0] < 1:
            raise ValueError(f"sources must have shape (N, 2), got {shape}")

    def matrix(self, points: NDArray[np.float64]) -> NDArray[np.float64]:
        """
        Return the matrix of the basis functions at ``points``.

        :param points: The points, shape ``(K, 2)``.
        :returns: The matrix, shape ``(K, N + 1)``, with a column of ones and then
            ``log|x_i - y_j|`` at row ``i`` and column ``j + 1``.
        """
        return np.asarray(self._matrix(jnp.asarray(points)))

    def fit(self, points: NDArray[np.float64], values: NDArray[np.float64]) -> Fit:
        """
        Fit the coefficients to ``values`` at ``points`` in the least squares sense.

        The solve uses the singular value decomposition ``A = U S V^T`` of the matrix
        ``A`` at ``points``, and returns ``V S^-1 U^T b`` for the data ``b``. A
        singular value is counted when it exceeds ``max(K, N + 1) ε s_1``, with ``s_1``
        the largest: the cut that ``numpy.linalg.matrix_rank`` uses. The routine
        ``jnp.linalg.lstsq`` drops the directions below such a cut without a word, and
        here they raise.

        :param points: The locations of the data, shape ``(K, 2)``.
        :param values: The data, one entry per row of ``points``, shape ``(K,)``.
        :returns: The fit.
        :raises RuntimeError: If the numerical rank of the matrix is below ``N + 1``,
            so that some direction of the coefficients is not determined by the data.
        """
        matrix = self._matrix(jnp.asarray(points))
        left, singular, right_t = jnp.linalg.svd(matrix, full_matrices=False)

        cutoff = max(matrix.shape) * self.EPSILON * float(singular[0])
        rank = int(jnp.sum(singular > cutoff))
        if rank < matrix.shape[1]:
            raise RuntimeError(
                f"the collocation matrix has numerical rank {rank}, below the "
                f"{matrix.shape[1]} coefficients: the smallest singular value is "
                f"{float(singular[-1]):.3e} against the cut {cutoff:.3e}; bring the "
                "lights closer to the star or use fewer of them"
            )

        coefficients = right_t.T @ ((left.T @ jnp.asarray(values)) / singular)
        return self.Fit(
            coefficients=np.asarray(coefficients),
            rank=rank,
            condition=float(singular[0] / singular[-1]),
        )

    def evaluate(
        self, coefficients: NDArray[np.float64], points: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """
        Return ``c_0 + sum_j c_j log|x - y_j|`` at ``points``.

        :param coefficients: The coefficients, shape ``(N + 1,)``.
        :param points: The points, shape ``(K, 2)``.
        :returns: The values, shape ``(K,)``.
        """
        values = self._matrix(jnp.asarray(points)) @ jnp.asarray(coefficients)
        return np.asarray(values)

    def rounding_bound(
        self, coefficients: NDArray[np.float64], points: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """
        Bound the rounding error of ``evaluate`` at each of ``points``.

        The bound is ``(N + 5) u sum_j |c_j| (|k_j| + 1)``, derived in the class
        docstring.

        :param coefficients: The coefficients, shape ``(N + 1,)``.
        :param points: The points, shape ``(K, 2)``.
        :returns: The bound at each point, shape ``(K,)``.
        """
        magnitudes = np.abs(self.matrix(points)) + 1.0
        unit_roundoff = 0.5 * self.EPSILON
        return (
            (len(self.sources) + 5)
            * unit_roundoff
            * (magnitudes @ np.abs(coefficients))
        )

    def _matrix(self, points: jax.Array) -> jax.Array:
        """
        Build the matrix of the basis functions at ``points``.

        :param points: The points, shape ``(K, 2)``.
        :returns: The matrix, shape ``(K, N + 1)``.
        """
        sources = jnp.asarray(self.sources)
        distance = jnp.hypot(
            points[:, None, 0] - sources[None, :, 0],
            points[:, None, 1] - sources[None, :, 1],
        )
        return jnp.concatenate([jnp.ones((len(points), 1)), jnp.log(distance)], axis=1)
