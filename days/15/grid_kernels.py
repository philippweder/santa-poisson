"""
The jitted array kernels of the multigrid solver: operator, smoother and transfers.

These are functions and not methods of a class because ``jax.jit`` compiles a function
of arrays, and a method would carry ``self`` into the trace. ``GridLevel`` is the one
caller and the layer that holds the level, the spacing and the shapes; these kernels
validate nothing.

Precision contract: ``float64`` throughout, with ``jax_enable_x64`` set at the top of
this module. No fast-math flag is set. The bounds that use this module hold for any
order of the four additions of the stencil, so they do not rest on XLA keeping it.
Every array is the grid of the interior points of a level, shape ``(n, n)`` with
``n = 2**level - 1``; the Dirichlet values on the rim of the square are 0 and are not
stored, each kernel adds the zero rim itself where its stencil reaches it.
"""

from functools import partial

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


@jax.jit
def apply_operator(u: jax.Array, scale: float) -> jax.Array:
    """
    Apply the 5-point operator ``A_h`` to the interior values ``u``.

    ``(A_h u)_ij = scale (4 u_ij - u_i-1,j - u_i+1,j - u_i,j-1 - u_i,j+1)``, with the
    value 0 outside the interior, which is the zero Dirichlet condition. The sum is
    written as ``(((4 u - a) - b) - c) - d`` with the neighbours ``a``, ``b``, ``c``,
    ``d`` at the indices ``i - 1``, ``i + 1``, ``j - 1``, ``j + 1``, the first index
    along ``x``; the compiler may regroup it, and no bound of this day depends on the
    order. The smoother, the residual, the stopping test and the coarse solve of the
    solver all call this one function.

    :param u: The values at the interior points, shape ``(n, n)``.
    :param scale: ``1 / h**2`` for the spacing ``h`` of the grid, a power of two, so
        that the product with it adds no rounding.
    :returns: ``A_h u``, shape ``(n, n)``.
    """
    padded = jnp.pad(u, 1)
    stencil = (
        4.0 * u
        - padded[:-2, 1:-1]
        - padded[2:, 1:-1]
        - padded[1:-1, :-2]
        - padded[1:-1, 2:]
    )
    return scale * stencil


@jax.jit
def residual(u: jax.Array, f: jax.Array, scale: float) -> jax.Array:
    """
    Return the residual ``f - A_h u``.

    :param u: The values, shape ``(n, n)``.
    :param f: The right-hand side, shape ``(n, n)``.
    :param scale: ``1 / h**2``, as for ``apply_operator``.
    :returns: The residual, shape ``(n, n)``.
    """
    return f - apply_operator(u, scale)


@partial(jax.jit, static_argnames="sweep_count")
def smooth(u: jax.Array, f: jax.Array, scale: float, *, sweep_count: int) -> jax.Array:
    """
    Run red-black Gauss-Seidel sweeps for ``A_h u = f``.

    A sweep updates the points with ``i + j`` even and then those with ``i + j`` odd,
    each with ``u += (f - A_h u) / d`` where ``d`` is the diagonal entry of ``A_h``.
    A point of one colour has only neighbours of the other, so in exact arithmetic
    this is the Gauss-Seidel update ``(f / scale + sum of the neighbours) / 4``,
    whatever the order of the points of that colour; in floating point the residual
    form differs from that update in the last bits. The diagonal is read from the
    operator itself, by applying it to a single value, so that the smoother and the
    operator cannot disagree.

    :param u: The values to smooth, shape ``(n, n)``.
    :param f: The right-hand side, shape ``(n, n)``.
    :param scale: ``1 / h**2``, as for ``apply_operator``.
    :param sweep_count: The number of sweeps, at least 0; static for compilation.
    :returns: The smoothed values, shape ``(n, n)``.
    """
    diagonal = apply_operator(jnp.ones((1, 1)), scale)[0, 0]
    colour = (jnp.arange(u.shape[0])[:, None] + jnp.arange(u.shape[1])[None, :]) % 2
    for _ in range(sweep_count):
        for parity in (0, 1):
            step = residual(u, f, scale) / diagonal
            u = jnp.where(colour == parity, u + step, u)
    return u


@jax.jit
def restrict(fine_field: jax.Array) -> jax.Array:
    """
    Restrict by full weighting, the stencil ``[1 2 1; 2 4 2; 1 2 1] / 16``.

    The coarse point ``q`` sits at the fine point ``2 q + 1`` in zero-based indices
    and reads the fine points ``2 q`` to ``2 q + 2``, all interior, so no rim value
    enters.

    :param fine_field: The values on the fine grid, shape ``(2 m + 1, 2 m + 1)``.
    :returns: The values on the coarse grid, shape ``(m, m)``.
    """
    size = (fine_field.shape[0] - 1) // 2
    rows = (
        0.25 * fine_field[0 : 2 * size : 2]
        + 0.5 * fine_field[1 : 2 * size : 2]
        + 0.25 * fine_field[2 : 2 * size + 1 : 2]
    )
    return (
        0.25 * rows[:, 0 : 2 * size : 2]
        + 0.5 * rows[:, 1 : 2 * size : 2]
        + 0.25 * rows[:, 2 : 2 * size + 1 : 2]
    )


def _interpolate_rows(coarse_field: jax.Array) -> jax.Array:
    """
    Interpolate linearly along the first axis, from ``m`` points to ``2 m + 1``.

    A coarse point keeps its value at the fine point ``2 q + 1``; the other fine points
    take the mean of their two coarse neighbours, with 0 beyond the rim.

    :param coarse_field: The values, shape ``(m, k)``.
    :returns: The values, shape ``(2 m + 1, k)``.
    """
    size = coarse_field.shape[0]
    padded = jnp.pad(coarse_field, ((1, 1), (0, 0)))
    between = 0.5 * (padded[:-1] + padded[1:])
    fine = jnp.zeros((2 * size + 1, coarse_field.shape[1]))
    return fine.at[1::2].set(coarse_field).at[0::2].set(between)


@jax.jit
def prolong(coarse_field: jax.Array) -> jax.Array:
    """
    Prolong by bilinear interpolation, along one axis and then the other.

    :param coarse_field: The values on the coarse grid, shape ``(m, m)``.
    :returns: The values on the fine grid, shape ``(2 m + 1, 2 m + 1)``.
    """
    return _interpolate_rows(_interpolate_rows(coarse_field).T).T
