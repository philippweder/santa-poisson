from dataclasses import dataclass
from typing import ClassVar

import fmm3dpy
import numpy as np
from numpy.typing import NDArray

from advent.solids.surface_mesh import SurfaceMesh
from lights import Lights


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class LaplaceFmm:
    """
    The potential and the field of the lights, by the fast multipole method.

    The potential of the lights is ``φ(x) = Σ_i q_i / (4π |x - x_i|)``, the sum over
    the ``n`` lights, and the field is its gradient. Summed directly, ``m`` points cost
    ``m n`` terms; ``fmm3dpy.lfmm3d`` groups the lights into a tree of boxes, replaces
    the lights of a far box by one expansion and sums only the near ones, which costs
    about ``m + n`` in work for a requested relative precision ``eps``. The kernel of
    ``lfmm3d`` has the factor ``1 / (4π)`` in it. The potential and the field at the
    lights themselves are not needed, so the flag ``pg`` stays 0.

    Precision contract: ``float64`` throughout. ``eps`` is the precision that is
    requested of the library, not a bound it proves, so every comparison against a
    direct sum owes a factor on it, which ``ExactnessCheck`` and ``GaussCheck``
    state.
    """

    MIN_EPS: ClassVar[float] = 1e-12
    """
    The smallest requested precision, a heuristic.

    Below it the request is under the rounding of a direct sum of ``n`` positive terms,
    about ``n`` machine epsilons, so asking for more only costs time.
    """

    MAX_EPS: ClassVar[float] = 1e-5
    """
    The largest requested precision; a policy limit of this day.

    It keeps the allowed errors of ``ExactnessCheck`` and ``GaussCheck``, which are
    factors of ten on it, below the scale error those checks must see.
    """

    lights: Lights
    """The point charges that make the potential."""

    eps: float
    """The relative precision requested of the multipole method."""

    def __post_init__(self) -> None:
        """
        Refuse a precision outside the range the checks are valid for.

        :raises ValueError: If ``eps`` is not in the range from ``MIN_EPS`` to
            ``MAX_EPS``.
        """
        if not self.MIN_EPS <= self.eps <= self.MAX_EPS:
            raise ValueError(
                f"eps must be in [{self.MIN_EPS:g}, {self.MAX_EPS:g}], got {self.eps}"
            )

    def potential(self, targets: NDArray[np.float64]) -> NDArray[np.float64]:
        """
        Return the potential at the ``targets``.

        :param targets: The points, shape ``(3, m)``.
        :returns: The potential ``φ`` at each target, shape ``(m,)``.
        """
        result = fmm3dpy.lfmm3d(
            eps=self.eps,
            sources=self.lights.points,
            charges=self.lights.charges,
            targets=targets,
            pg=0,
            pgt=1,
        )
        return np.asarray(result.pottarg, dtype=np.float64)

    def gradient(self, targets: NDArray[np.float64]) -> NDArray[np.float64]:
        """
        Return the gradient of the potential at the ``targets``.

        :param targets: The points, shape ``(3, m)``.
        :returns: The gradient ``∇φ`` at each target, shape ``(3, m)``.
        """
        result = fmm3dpy.lfmm3d(
            eps=self.eps,
            sources=self.lights.points,
            charges=self.lights.charges,
            targets=targets,
            pg=0,
            pgt=2,
        )
        return np.asarray(result.gradtarg, dtype=np.float64)

    def mean_over(self, surface: SurfaceMesh) -> float:
        """
        Return the mean of the potential over the area of a triangle mesh.

        The mean is ``Σ_t A_t φ(c_t) / Σ_t A_t`` over the triangles ``t``, with the area
        ``A_t`` and the centroid ``c_t`` of each: a quadrature with one node per
        triangle, a heuristic. It is not exact near a light, where the potential changes
        on a scale below a triangle; it agreed closely, with a small bias above it, with
        a dense area-weighted random sample of the mesh for the default lights and for
        the fewest, and was not compared for the most. The levels of the picture are
        multiples of it because it moves little with the lights drawn, where the largest
        value on the grid does not.

        :param surface: The triangle mesh.
        :returns: The mean potential over the mesh.
        """
        corners = surface.points.T[surface.triangles]
        areas = 0.5 * np.linalg.norm(
            np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]),
            axis=1,
        )
        centroids = corners.mean(axis=1)
        return float(np.sum(areas * self.potential(centroids.T)) / np.sum(areas))
