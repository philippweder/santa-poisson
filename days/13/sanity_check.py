from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from numpy.typing import NDArray

from advent.shapes.shape import Shape
from boundary_data import BoundaryData
from fundamental_solutions import FundamentalSolutions
from light_string import LightString


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class SanityCheck:
    """
    The two checks that a wrong fit must fail before the picture is written.

    Exactness. The data is the trace of ``log|x - y_k|`` for one light ``y_k``, which
    the method represents exactly, with ``c_k = 1`` and every other coefficient 0. Let
    ``A`` be the collocation matrix, of size ``M`` by ``N + 1``, and ``κ`` its
    condition number. The data is ``A e_k`` up to the rounding of a second evaluation
    of the logarithm, and the solve is the SVD solve of ``FundamentalSolutions.fit``.
    The computed coefficients solve a perturbed problem, with ``‖E‖ ≤ p ε ‖A‖`` for
    the matrix and ``‖δ‖ ≤ p ε ‖b‖`` for the data, and ``p`` a modest function of the
    sizes. The system is consistent, so the term of the perturbation that scales with
    the residual is absent and, to first order, ``‖Δc‖ ≤ ‖A⁺‖ (‖E‖ ‖e_k‖ + ‖δ‖)``.
    With ``‖b‖ ≤ ‖A‖ ‖e_k‖ = ‖A‖`` that is ``2 p ε κ`` in the Euclidean norm. The check
    takes ``p = max(M, N + 1)``, the factor of the rank cut of the fit, and the factor
    ``SOLVE_FACTOR`` for the 2 with a margin. Both are heuristics, not derived bounds:
    the growth of the LAPACK constants with the sizes is not worked out here. The size
    of the exact coefficient vector is 1, and the zero vector is off by 1, so an
    allowed error that is not below 1 would pass the zero function and is refused.
    The rank cut keeps ``κ`` below ``1 / (p ε)``, so that refusal fires for ``κ``
    between ``1 / (SOLVE_FACTOR p ε)`` and that cut.

    Scale. The difference ``u_N - u`` of the fit and the exact solution is harmonic in
    the star, because ``u_N`` has its singularities at the lights outside, so by the
    maximum principle its largest absolute value in the star is at most its largest
    value on the boundary. The data is ``Re((z - z_c)^3)``, a harmonic polynomial that
    is its own extension. The boundary residual ``e`` is the largest ``|u_N - g|`` over
    boundary points ``DENSITY`` times denser than the collocation points, and it must
    not exceed ``BOUNDARY_TOLERANCE`` times ``max|g|``. A solution scaled by ``1 + s``
    moves the residual at the point of ``max|g|`` by about ``s max|g|``, so a scale of
    1.001 exceeds the tolerance once the fit is as good as the tolerance asks.

    The error at the grid points inside the star must not exceed
    ``GAP_ALLOWANCE e + (GAP_ALLOWANCE + 1) R``. Here ``R`` is the largest sum of
    ``FundamentalSolutions.rounding_bound`` and ``BoundaryData.cubic_rounding_bound``
    over the boundary and grid points. The computed error at a point is within ``R`` of
    the true one, and so is ``e``. ``GAP_ALLOWANCE`` is the factor between the sampled
    largest residual and the largest over the whole boundary, a heuristic and not a
    bound: the residual is a sum of logarithms of sources at least ``distance`` away,
    so it oscillates on a scale set by the smaller of ``distance`` and the spacing of
    the lights, and the samples are ``DENSITY`` times closer than the spacing of the
    collocation points, which is about half that of the lights.

    Precision contract: ``float64`` throughout, with no fast-math flag.
    """

    SOLVE_FACTOR: ClassVar[float] = 4.0
    """
    The constant that turns ``p ε κ`` into the allowed error of the exactness check.

    A heuristic: twice the 2 of the first order bound, a margin and not a derivation.
    """

    BOUNDARY_TOLERANCE: ClassVar[float] = 2e-4
    """
    The largest boundary residual of the scale check, in units of ``max|g|``.

    A policy choice, fixed before the code. It lies above the residual of a good fit
    and below the 1e-3 that a scale of 1.001 adds.
    """

    DENSITY: ClassVar[int] = 10
    """
    The boundary points of the scale check per collocation point.

    A policy choice, a heuristic: ten samples fall in each gap between collocation
    points; ``GAP_ALLOWANCE`` covers what lies between the samples.
    """

    GAP_ALLOWANCE: ClassVar[float] = 2.0
    """
    The factor between the sampled and the largest boundary residual of the whole curve.

    A heuristic: a round margin. The residual oscillates on the scale of the spacing
    of the lights, and the samples are much closer than that.
    """

    @dataclass(frozen=True, slots=True, kw_only=True)
    class Outcome:
        """One comparison of a check."""

        name: str
        """A short description of what was measured."""

        measured: float
        """The measured value."""

        allowed: float
        """The largest value that is accepted."""

    lights: LightString
    """The star and its string of lights."""

    basis: FundamentalSolutions
    """The method, with the lights as source points."""

    grid: NDArray[np.float64]
    """The grid points inside the star, shape ``(K, 2)``, with ``K >= 1``."""

    def __post_init__(self) -> None:
        """
        Refuse a grid that is not a non-empty list of planar points.

        :raises ValueError: If ``grid`` does not have shape ``(K, 2)`` with ``K >= 1``.
        """
        shape = self.grid.shape
        if shape[1:] != (Shape.GDIM,) or shape[0] < 1:
            raise ValueError(f"grid must have shape (K, 2) with K >= 1, got {shape}")

    def run(self) -> list[Outcome]:
        """
        Run the exactness check, then the scale check.

        :returns: The comparisons made, each within its allowed value.
        :raises RuntimeError: If a comparison fails, naming the measured and the
            allowed value, or if the allowed error of the exactness check is not below
            the size of the coefficients.
        """
        exactness = self.check_exactness()
        return [exactness, *self.check_scale()]

    def check_exactness(self) -> Outcome:
        """
        Fit the trace of the logarithm of one light and compare with the unit vector.

        The light is the middle one, and its trace is evaluated here with the formula
        ``log|x - y_k| = log(|x - y_k|^2) / 2`` in NumPy, not by the code of the fit.

        :returns: The Euclidean norm of the coefficients minus the unit vector, and the
            allowed norm.
        :raises RuntimeError: If the norm is above the allowed error, or the allowed
            error is not below 1.
        """
        collocation = self.lights.collocation
        light = self.lights.light_count // 2
        offset = collocation - self.basis.sources[light]
        data = 0.5 * np.log(offset[:, 0] ** 2 + offset[:, 1] ** 2)
        fit = self.basis.fit(collocation, data)

        exact = np.zeros(len(self.basis.sources) + 1)
        exact[1 + light] = 1.0
        measured = float(np.linalg.norm(fit.coefficients - exact))
        allowed = (
            self.SOLVE_FACTOR
            * max(len(collocation), len(exact))
            * self.basis.EPSILON
            * fit.condition
        )
        # The zero vector is off by the norm of the exact vector, 1. Written as a
        # negation, so that a NaN allowed error fails too.
        if not allowed < 1.0:
            raise RuntimeError(
                f"exactness check failed: the allowed error {allowed:.3e} is not below "
                "1, the size of the coefficients, so it does not exclude the zero "
                f"vector; the condition number is {fit.condition:.3e}"
            )
        # Written as a negation, so that a NaN error fails the check.
        if not measured <= allowed:
            raise RuntimeError(
                f"exactness check failed: the coefficients of the trace of light "
                f"{light} are off the unit vector by {measured:.3e}, allowed "
                f"{allowed:.3e}"
            )
        return self.Outcome(name="exactness", measured=measured, allowed=allowed)

    def check_scale(self) -> tuple[Outcome, Outcome]:
        """
        Fit ``Re((z - z_c)^3)`` and compare the fit with it on the boundary and inside.

        :returns: The boundary residual and the interior error, each with its allowed
            value.
        :raises RuntimeError: If the boundary residual is above ``BOUNDARY_TOLERANCE``
            times ``max|g|``, or the interior error above its allowance.
        """
        data = BoundaryData(centre=self.lights.centroid)
        collocation = self.lights.collocation
        coefficients = self.basis.fit(collocation, data.cubic(collocation)).coefficients

        dense = self.lights.boundary(self.DENSITY * self.lights.collocation_count)
        residual = self._error(coefficients, data, dense)
        residual_allowed = self.BOUNDARY_TOLERANCE * float(
            np.max(np.abs(data.cubic(dense)))
        )
        # Written as a negation, so that a NaN residual fails the check.
        if not residual <= residual_allowed:
            raise RuntimeError(
                f"scale check failed: the boundary residual is {residual:.3e}, "
                f"allowed {residual_allowed:.3e}"
            )

        interior = self._error(coefficients, data, self.grid)
        rounding = max(
            float(
                np.max(
                    self.basis.rounding_bound(coefficients, points)
                    + data.cubic_rounding_bound(points)
                )
            )
            for points in (dense, self.grid)
        )
        interior_allowed = (
            self.GAP_ALLOWANCE * residual + (self.GAP_ALLOWANCE + 1.0) * rounding
        )
        if not interior <= interior_allowed:
            raise RuntimeError(
                f"scale check failed: the interior error is {interior:.3e}, allowed "
                f"{interior_allowed:.3e}"
            )
        return (
            self.Outcome(
                name="boundary residual", measured=residual, allowed=residual_allowed
            ),
            self.Outcome(
                name="interior error", measured=interior, allowed=interior_allowed
            ),
        )

    def _error(
        self,
        coefficients: NDArray[np.float64],
        data: BoundaryData,
        points: NDArray[np.float64],
    ) -> float:
        """
        Return the largest error of the fit against the exact cubic at ``points``.

        :param coefficients: The coefficients of the fit, shape ``(N + 1,)``.
        :param data: The boundary data, whose cubic is the exact solution.
        :param points: The points, shape ``(K, 2)``.
        :returns: The largest ``|u_N - Re((z - z_c)^3)|`` over the ``(K, 2)`` array.
        """
        fitted = self.basis.evaluate(coefficients, points)
        return float(np.max(np.abs(fitted - data.cubic(points))))
