from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

import grid_kernels

jax.config.update("jax_enable_x64", True)


@dataclass(frozen=True, slots=True, kw_only=True)
class GridLevel:
    """
    One grid of the multigrid hierarchy: ``n = 2**level - 1`` interior points a side.

    The grid covers the unit square with the spacing ``h = 2**-level``, and the values
    at its points are zero on the rim of the square, where they are not stored. Level 1
    has the single interior point ``(1/2, 1/2)`` and is the coarsest level. The
    operator ``A_h`` is the 5-point finite-difference Laplacian rediscretised on this
    grid, applied by ``grid_kernels.apply_operator``, the one function that applies
    it. This class holds the level and calls the jitted kernels with its spacing.

    Every array of the methods is the grid of interior points of one level, shape
    ``(size, size)``, the first index along ``x``.

    Precision contract: ``float64``, as in ``grid_kernels``.
    """

    level: int
    """The level, at least 1; level 1 is the coarsest."""

    def __post_init__(self) -> None:
        """
        Refuse a level below 1.

        :raises ValueError: If ``level`` is below 1.
        """
        if self.level < 1:
            raise ValueError(f"level must be at least 1, got {self.level}")

    @property
    def size(self) -> int:
        """The number of interior points along each axis, ``2**level - 1``."""
        return 2**self.level - 1

    @property
    def spacing(self) -> float:
        """The grid spacing ``h = 2**-level``, exact in floating point."""
        return 2.0**-self.level

    @property
    def scale(self) -> float:
        """``1 / h**2 = 4**level``, a power of two, exact in floating point."""
        return 4.0**self.level

    @property
    def diagonal(self) -> float:
        """The diagonal entry of ``A_h``, read from the operator by applying it."""
        return float(grid_kernels.apply_operator(jnp.ones((1, 1)), self.scale)[0, 0])

    @property
    def zero_values(self) -> jax.Array:
        """The zero array of this grid, shape ``(size, size)``."""
        return jnp.zeros((self.size, self.size))

    @property
    def coordinates(self) -> NDArray[np.float64]:
        """The coordinate ``i h`` of the interior points along one axis, ``(size,)``."""
        return self.spacing * np.arange(1, self.size + 1, dtype=np.float64)

    def residual(self, grid_values: jax.Array, rhs: jax.Array) -> jax.Array:
        """
        Return the residual of an approximate solution.

        :param grid_values: The approximate solution, shape ``(size, size)``.
        :param rhs: The right-hand side, shape ``(size, size)``.
        :returns: The residual.
        :raises ValueError: If either array does not have shape ``(size, size)``; an
            array that is too small would otherwise broadcast without a word.
        """
        self._require_shape(grid_values, self.size, name="grid_values")
        self._require_shape(rhs, self.size, name="rhs")
        return grid_kernels.residual(grid_values, rhs, self.scale)

    def norm(self, grid_values: jax.Array) -> float:
        """
        Return the grid ``l2`` norm of a field, ``h`` times its 2-norm.

        :param grid_values: The values at the interior points.
        :returns: The norm.
        """
        return self.spacing * float(jnp.linalg.norm(grid_values))

    def smooth(
        self, grid_values: jax.Array, rhs: jax.Array, *, sweep_count: int
    ) -> jax.Array:
        """
        Run red-black Gauss-Seidel sweeps for ``A_h u = rhs``.

        :param grid_values: The values to smooth, shape ``(size, size)``.
        :param rhs: The right-hand side, shape ``(size, size)``.
        :param sweep_count: The number of sweeps.
        :returns: The smoothed field.
        :raises ValueError: If either array does not have shape ``(size, size)``.
        """
        self._require_shape(grid_values, self.size, name="grid_values")
        self._require_shape(rhs, self.size, name="rhs")
        return grid_kernels.smooth(
            grid_values, rhs, self.scale, sweep_count=sweep_count
        )

    def solve_exactly(self, rhs: jax.Array) -> jax.Array:
        """
        Solve ``A_h u = rhs`` directly on the coarsest level.

        The coarsest grid has one point, so ``A_h`` is the 1 by 1 matrix of its
        ``diagonal`` and the solution is the quotient.

        :param rhs: The right-hand side, shape ``(1, 1)``.
        :returns: The solution, shape ``(1, 1)``.
        :raises ValueError: If this is not level 1.
        """
        if self.level != 1:
            raise ValueError(f"a direct solve needs level 1, got level {self.level}")
        return rhs / self.diagonal

    def restrict(self, grid_values: jax.Array) -> jax.Array:
        """
        Restrict a field of this grid to the next coarser one by full weighting.

        :param grid_values: The values at the interior points.
        :returns: The field on level ``level - 1``.
        :raises ValueError: If the field does not have shape ``(size, size)``, or
            this is level 1, which has no coarser level.
        """
        self._require_shape(grid_values, self.size)
        if self.level == 1:
            raise ValueError("level 1 has no coarser level to restrict to")
        return grid_kernels.restrict(grid_values)

    def prolong(self, grid_values: jax.Array) -> jax.Array:
        """
        Prolong a field of the next coarser grid to this one, bilinearly.

        :param grid_values: The values on level ``level - 1``.
        :returns: The field on this grid.
        :raises ValueError: If this is level 1, or the field does not have the shape
            of level ``level - 1``.
        """
        if self.level == 1:
            raise ValueError("level 1 has no coarser level to prolong from")
        self._require_shape(grid_values, (self.size - 1) // 2)
        return grid_kernels.prolong(grid_values)

    def embed(self, grid_values: jax.Array) -> NDArray[np.float64]:
        """
        Embed a field in the ``(size + 2, size + 2)`` array of the whole square.

        This is how the figure draws a grid: the interior values with the rim of the
        square, where the iterate is 0.

        :param grid_values: The values at the interior points.
        :returns: The array with a rim of zeros of width 1.
        :raises ValueError: If the field does not have shape ``(size, size)``.
        """
        self._require_shape(grid_values, self.size)
        return np.pad(np.asarray(grid_values, dtype=np.float64), 1)

    @staticmethod
    def _require_shape(
        grid_values: jax.Array, side: int, *, name: str = "the field"
    ) -> None:
        """
        Refuse an array that is not square with the expected length.

        :param grid_values: The array to check.
        :param side: The length that each axis must have.
        :param name: What the array is, for the message.
        :raises ValueError: If the shape of the array is not ``(side, side)``.
        """
        if grid_values.shape != (side, side):
            raise ValueError(
                f"{name} needs shape {(side, side)}, got {grid_values.shape}"
            )
