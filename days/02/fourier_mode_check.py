import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from numpy.typing import NDArray

from fourier_poisson_solver import FourierPoissonSolver


@dataclass(frozen=True, slots=True, kw_only=True)
class FourierModeCheck:
    """
    The sanity check of day 02: the solver against manufactured Fourier modes.

    For ``f = cos(2π k1 x) cos(2π k2 y)`` with integers ``k1, k2``, not both zero and
    ``|k1|, |k2| < n / 2``, the exact solution is ``f / (4π² (k1² + k2²))``. The error
    of a mode is the Euclidean norm, over the ``n²`` grid points, of the computed
    solution minus that value, and it must not exceed ``allowed_error``.

    The bound rests on the conditioning of the problem. The smallest eigenvalue of
    ``-Δ`` on mean-zero functions is ``4π²``, so a perturbation ``δf`` of the data moves
    the solution by at most ``|δf| / (4π²)`` in the Euclidean norm, whatever the mode.
    The data of a mode has norm at most ``n``, since ``|f| <= 1`` at ``n²`` points.

    Let ``L = 2 log₂ n``, the number of stages of the FFT of ``n²`` points, and ``η``,
    ``s`` and ``d`` the constants ``STAGE_ERROR``, ``SAMPLING_ERROR`` and
    ``DIVISION_ERROR``. To first order the error is at most ``n / (4π²)`` times the sum
    of four terms. The forward FFT leaves an error ``L η`` in the transform, which the
    quotient scales by at most ``1 / (4π²)``. The inverse FFT adds ``L η`` times the
    norm of the solution, at most ``n / (4π²)``. The samples of ``f`` differ from the
    exact mode by a perturbation ``δ``, and the solve and the reference ``f / λ`` of
    the check differ on ``δ`` by multipliers in magnitude at most ``1 / (4π²)``, which
    gives ``s``. The quotients add ``d``.

    The bound is uniform in the mode, and so loose for the modes of high wavenumber,
    whose solutions are small: it is the worst case over the places where rounding
    noise of the transform lands, not an estimate of the error of each mode.

    The modes have mean zero, so they do not test the zero mode. The second check adds
    the constant ``c = OFFSET`` to the samples of the first mode. The solver sets the
    zero mode to 0, so the solution is linear in the data and takes ``f + c`` to what
    it takes ``f`` to, and the reference is the same ``f / λ``. A solver that keeps the
    zero mode returns the constant ``c`` divided by the eigenvalue it uses for that
    mode more. With the placeholder ``4π²`` of the quotient that is the norm
    ``n c / (4π²)`` over the grid, far above the bound. The bound is the one above
    with two changes, for the samples ``g`` of ``f + c`` that the solver receives. The
    data norm is at most ``n (1 + c)``, which multiplies the forward FFT term by
    ``1 + c``. The sum rounds each sample by at most ``u (1 + c)``, a perturbation of
    norm at most ``n (1 + c) u`` with multipliers in magnitude at most ``1 / (4π²)``,
    which adds ``(1 + c) u``. The relative error is then
    ``((1 + c) + 1) L η + s + (1 + c) u + d``.

    The growth ``L η`` follows the analysis of the radix-2 FFT in Higham, Accuracy and
    Stability of Numerical Algorithms, 2nd ed., chapter 24
    (doi:10.1137/1.9780898718027). Its statement was not read at the source, and other
    ``n`` use other radices, so ``STAGE_ERROR`` is an admitted heuristic.
    """

    UNIT_ROUNDOFF: ClassVar[float] = float(np.finfo(np.float64).eps) / 2.0
    """The unit roundoff ``u`` of binary64 with rounding to nearest, ``2⁻⁵³``."""

    STAGE_ERROR: ClassVar[float] = 8.0 * UNIT_ROUNDOFF
    """
    The relative error ``η`` of one radix-2 stage of the FFT in the Euclidean norm.

    A stage multiplies by rounded twiddle factors and adds, a few ``u`` each. The
    factor 8 is a heuristic rounding up, not a derived constant.
    """

    SAMPLING_ERROR: ClassVar[float] = (12.0 * math.pi + 5.0) * UNIT_ROUNDOFF
    """
    The absolute error ``s`` of one sample of ``f``, which is at most 1 in size.

    The phase has three roundings, ``6π u`` below ``2π``, and the cosine adds ``2 u``.
    Two factors add and their product adds ``u``: ``2 (6π + 2) u + u``.
    """

    DIVISION_ERROR: ClassVar[float] = 8.0 * UNIT_ROUNDOFF
    """
    The relative error ``d`` of the quotient by an eigenvalue, solver and reference.

    The solver and the reference form the eigenvalue from the same two floats, ``4 π²``
    as Python computes it and the integer ``k1² + k2²``, by one product, so both hold
    the same rounded eigenvalue and its rounding error cancels in their difference.
    What stays is one rounding of the quotient on each side: ``u`` in the solver and
    ``u`` in the reference, ``2 u`` in all. The value ``8 u`` is that bound rounded up
    by a factor 4, a margin and not a tight bound.
    """

    OFFSET: ClassVar[float] = 1.0
    """
    The constant ``c`` added to the samples in the second check.

    Any ``c`` with ``n c / (4π²)`` far above the bound exposes a kept zero mode. 1 is
    the size of the samples, so the bound grows by a factor below 3/2.
    """

    MODES: ClassVar[tuple[tuple[int, int], ...]] = ((1, 0), (2, 3))
    """The wavenumbers ``(k1, k2)`` checked for every grid, besides the highest mode."""

    solver: FourierPoissonSolver
    """The solver under test."""

    def __post_init__(self) -> None:
        """
        Refuse a grid too small for the modes.

        :raises ValueError: If a mode of ``MODES`` has ``|k| >= n / 2``.
        """
        for k1, k2 in self.MODES:
            if 2 * max(abs(k1), abs(k2)) >= self.solver.n:
                raise ValueError(
                    f"the mode {(k1, k2)} needs |k| < n / 2, got n={self.solver.n}"
                )

    @property
    def allowed_error(self) -> float:
        """
        The largest error of a mode that is accepted.

        It is ``(n / 4π²) (2 L η + s + d)``, derived in the class docstring.
        """
        stages = 2.0 * math.log2(self.solver.n)
        relative = (
            2.0 * stages * self.STAGE_ERROR + self.SAMPLING_ERROR + self.DIVISION_ERROR
        )
        return self.solver.n / (4.0 * math.pi**2) * relative

    @property
    def allowed_offset_error(self) -> float:
        """
        The largest error of a mode with a constant added that is accepted.

        It is ``(n / 4π²) (((1 + c) + 1) L η + s + (1 + c) u + d)`` with ``c`` equal to
        ``OFFSET``, derived in the class docstring.
        """
        stages = 2.0 * math.log2(self.solver.n)
        scale = 1.0 + self.OFFSET
        relative = (
            (scale + 1.0) * stages * self.STAGE_ERROR
            + self.SAMPLING_ERROR
            + scale * self.UNIT_ROUNDOFF
            + self.DIVISION_ERROR
        )
        return self.solver.n / (4.0 * math.pi**2) * relative

    @property
    def highest_mode(self) -> tuple[int, int]:
        """The mode ``(m, m - 1)`` with ``m`` the largest integer below ``n / 2``."""
        highest = (self.solver.n - 1) // 2
        return (highest, highest - 1)

    def _sampled_mode(
        self, mode: tuple[int, int]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """
        Return the samples of a cosine and its exact solution at the grid points.

        :param mode: The wavenumbers ``(k1, k2)``.
        :returns: The samples of ``cos(2π k1 x) cos(2π k2 y)`` and ``f / (4π² (k1² +
            k2²))`` for those samples ``f``, each of shape ``(n, n)``.
        """
        n = self.solver.n
        k1, k2 = mode
        index = np.arange(n)
        # The integer product is reduced modulo n before it meets 2π, so the phase
        # stays below 2π and its rounding does not grow with the wavenumber.
        phase_x = 2.0 * math.pi * ((k1 * index) % n) / n
        phase_y = 2.0 * math.pi * ((k2 * index) % n) / n
        source: NDArray[np.float64] = (
            np.cos(phase_x)[:, None] * np.cos(phase_y)[None, :]
        )
        return source, source / (4.0 * math.pi**2 * (k1**2 + k2**2))

    def error(self, mode: tuple[int, int]) -> float:
        """
        Return the error of the solver for one pair of wavenumbers.

        :param mode: The wavenumbers ``(k1, k2)``.
        :returns: The Euclidean norm over the grid points of the computed solution
            minus ``f / (4π² (k1² + k2²))``.
        """
        source, exact = self._sampled_mode(mode)
        return float(np.linalg.norm(self.solver.solve(source) - exact))

    def offset_error(self, mode: tuple[int, int]) -> float:
        """
        Return the error of the solver when ``OFFSET`` is added to the samples.

        :param mode: The wavenumbers ``(k1, k2)``.
        :returns: The Euclidean norm over the grid points of the solution for the
            samples plus ``OFFSET``, minus the exact solution ``f / (4π² (k1² + k2²))``
            for the samples ``f`` of the cosine alone.
        """
        source, exact = self._sampled_mode(mode)
        return float(np.linalg.norm(self.solver.solve(source + self.OFFSET) - exact))

    def verify(self) -> float:
        """
        Check every mode and return the largest error.

        :returns: The largest error over ``MODES`` and ``highest_mode``.
        :raises RuntimeError: If the error of a mode is larger than ``allowed_error``,
            naming the mode, the measured error and the allowed one.
        """
        worst = 0.0
        for mode in (*self.MODES, self.highest_mode):
            measured = self.error(mode)
            # Written as a negated comparison so that a NaN error fails the check.
            if not measured <= self.allowed_error:
                raise RuntimeError(
                    f"the Fourier solve is wrong for the mode {mode}: measured error "
                    f"{measured:.3e}, allowed {self.allowed_error:.3e}"
                )
            worst = max(worst, measured)
        return worst

    def verify_offset(self) -> float:
        """
        Check that a constant added to the source does not change the solution.

        The first mode of ``MODES`` serves: the zero mode does not depend on the mode,
        and the bound is uniform in it.

        :returns: The error of that mode with the constant added.
        :raises RuntimeError: If the error is larger than ``allowed_offset_error``,
            naming the mode, the measured error and the allowed one.
        """
        mode = self.MODES[0]
        measured = self.offset_error(mode)
        # Written as a negated comparison so that a NaN error fails the check.
        if not measured <= self.allowed_offset_error:
            raise RuntimeError(
                f"a constant {self.OFFSET} added to the source changes the Fourier "
                f"solve for the mode {mode}: measured error {measured:.3e}, allowed "
                f"{self.allowed_offset_error:.3e}"
            )
        return measured
