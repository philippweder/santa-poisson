import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

jax.config.update("jax_enable_x64", True)


@dataclass(frozen=True, slots=True, kw_only=True)
class FourierPoissonSolver:
    """
    Solve the Poisson problem on the periodic unit square with the FFT.

    The problem is ``-Δu = f - mean(f)`` with ``u`` of mean zero. The data ``f`` is
    sampled at the points ``(i / n, j / n)``, ``i, j = 0, …, n - 1``, with the first
    index along ``x``. Each Fourier mode ``exp(2πi (k1 x + k2 y))`` is an eigenfunction
    of ``-Δ`` with eigenvalue ``4π² (k1² + k2²)``, so the solution divides the
    transform of ``f`` by that number and sets the zero mode to 0.
    """

    n: int
    """The number of grid points along each axis."""

    def __post_init__(self) -> None:
        """
        Refuse a grid without points.

        :raises ValueError: If ``n`` is not positive.
        """
        if self.n < 1:
            raise ValueError(f"n must be positive, got {self.n}")

    @property
    def wavenumbers(self) -> NDArray[np.int64]:
        """
        The integer wavenumbers along one axis, in the order of ``numpy.fft``.

        They run ``0, 1, …`` up to ``(n - 1) // 2``, then ``-(n // 2), …, -1``. They are
        integers, so no rounding enters the wavenumbers.
        """
        return np.concatenate(
            [np.arange(0, (self.n - 1) // 2 + 1), np.arange(-(self.n // 2), 0)]
        )

    def solve(self, source: NDArray[np.float64]) -> NDArray[np.float64]:
        """
        Return the mean-zero solution at the grid points.

        A sample that is NaN or infinite spoils every value of the transform, so the
        solution is then NaN or infinite everywhere; nothing is repaired.

        :param source: The samples of ``f``, shape ``(n, n)``.
        :returns: The samples of ``u``, shape ``(n, n)``.
        :raises ValueError: If ``source`` does not have shape ``(n, n)``.
        """
        if source.shape != (self.n, self.n):
            raise ValueError(
                f"source must have shape ({self.n}, {self.n}), got {source.shape}"
            )

        k = self.wavenumbers
        k_squared = jnp.asarray(k[:, None] ** 2 + k[None, :] ** 2, dtype=jnp.float64)
        is_zero_mode = k_squared == 0.0
        # The zero mode has eigenvalue 0: its quotient is replaced, never computed.
        eigenvalue = 4.0 * math.pi**2 * jnp.where(is_zero_mode, 1.0, k_squared)
        transform = jnp.fft.fft2(jnp.asarray(source, dtype=jnp.float64))
        solution_transform = jnp.where(is_zero_mode, 0.0, transform / eigenvalue)
        return np.asarray(jnp.fft.ifft2(solution_transform).real, dtype=np.float64)
