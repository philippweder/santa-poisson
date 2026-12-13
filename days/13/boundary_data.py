from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True, kw_only=True)
# housestyle: ignore[dataclass-unvalidated] any centre is legal; a NaN gives NaN data
class BoundaryData:
    """
    The two boundary functions of day 13, taken about one centre.

    The picture uses ``cosine``, ``g = cos(5 θ)`` with ``θ`` the polar angle about the
    centre. The sanity check uses ``cubic``, ``Re((z - z_c)^3)`` with ``z = x + i y``
    and ``z_c`` the centre as a complex number. It is the harmonic polynomial
    ``x'^3 - 3 x' y'^2`` in the coordinates ``x', y'`` about the centre: its Laplacian
    is ``6 x' - 6 x' = 0``. It is therefore its own harmonic extension, and its value
    at an inner point is the exact solution there for the data it takes on the
    boundary.

    Rounding of ``cubic``. Each coordinate difference ``x' = x - c_x`` carries a
    relative error ``u``, which the cube triples. The cube itself adds ``2 u`` if the
    library power is accurate to one unit in the last place, so ``x'^3`` has at most
    ``5 u |x'|^3``. In ``x' y'^2`` the two differences add ``u`` and ``2 u`` and the
    square and the product add ``2 u``, and the factor 3 adds ``u``: at most ``6 u`` of
    ``3 |x'| y'^2``. The final difference adds ``u |result|``. The sum is at most
    ``6 u |x'|^3 + 21 u |x'| y'^2``. The bound ``cubic_rounding_bound`` returns,
    ``10 u (|x'|^3 + 3 |x'| y'^2)``, covers it with room, which also holds the terms
    of order ``u^2`` that are dropped. The one-ulp accuracy of the library power is an
    assumption about the library, not a theorem.
    """

    FREQUENCY: ClassVar[int] = 5
    """The number of periods of ``cosine`` around the centre, one per tip."""

    UNIT_ROUNDOFF: ClassVar[float] = 0.5 * float(np.finfo(np.float64).eps)
    """The unit roundoff ``u`` of binary64 with rounding to nearest, ``2^-53``."""

    centre: tuple[float, float]
    """The point about which the polar angle and the cubic are taken."""

    def cosine(self, points: NDArray[np.float64]) -> NDArray[np.float64]:
        """
        Return ``cos(5 θ)`` at ``points``, with ``θ`` the polar angle about the centre.

        :param points: The points, shape ``(K, 2)``.
        :returns: The values, shape ``(K,)``.
        """
        x, y = self._relative(points)
        return np.cos(self.FREQUENCY * np.arctan2(y, x))

    def cubic(self, points: NDArray[np.float64]) -> NDArray[np.float64]:
        """
        Return ``Re((z - z_c)^3)`` at ``points``.

        :param points: The points, shape ``(K, 2)``.
        :returns: The values, shape ``(K,)``.
        """
        x, y = self._relative(points)
        return x**3 - 3.0 * x * y**2

    def cubic_rounding_bound(self, points: NDArray[np.float64]) -> NDArray[np.float64]:
        """
        Bound the rounding error of ``cubic`` at each of ``points``.

        The bound is ``10 u (|x'|^3 + 3 |x'| y'^2)`` with ``u`` the unit roundoff,
        derived in the class docstring.

        :param points: The points, shape ``(K, 2)``.
        :returns: The bound at each point, shape ``(K,)``.
        """
        x, y = self._relative(points)
        terms = np.abs(x) ** 3 + 3.0 * np.abs(x) * y**2
        return 10.0 * self.UNIT_ROUNDOFF * terms

    def _relative(
        self, points: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """
        Return the coordinates of ``points`` relative to the centre.

        :param points: The points, shape ``(K, 2)``.
        :returns: The first and the second coordinate, each of shape ``(K,)``.
        """
        return points[:, 0] - self.centre[0], points[:, 1] - self.centre[1]
