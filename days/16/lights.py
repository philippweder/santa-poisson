from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Lights:
    """
    The lights of the tree as point charges, with the brightest ones marked.

    Equality is identity, as for ``SurfaceMesh``. The arrays are read-only copies of the
    arguments. This record checks only the shapes. That the charges are positive and
    finite, and that every light stands outside the tree at its offset, are the
    conditions the picture depends on, and ``PlacementCheck`` measures them on this
    record, so a record that refused them itself would leave that check nothing to see.
    """

    GDIM: ClassVar[int] = 3
    """The number of coordinates of a point: the lights stand in space."""

    TABLE_NDIM: ClassVar[int] = 2
    """The number of axes of ``points``: a table of coordinates."""

    points: NDArray[np.float64]
    """The positions, shape ``(3, n)``, the layout ``fmm3dpy`` takes for sources."""

    charges: NDArray[np.float64]
    """The charge ``q_i`` of each light, shape ``(n,)``."""

    bright: NDArray[np.bool_]
    """Whether a light is one of the few that carry a larger charge, shape ``(n,)``."""

    def __post_init__(self) -> None:
        """
        Check the shapes and replace the arrays by read-only copies.

        :raises ValueError: If ``points`` does not have shape ``(3, n)`` with ``n``
            positive, or ``charges`` or ``bright`` does not have shape ``(n,)``.
        """
        points = np.array(self.points, dtype=np.float64)
        if (
            points.ndim != self.TABLE_NDIM
            or points.shape[0] != self.GDIM
            or points.shape[1] < 1
        ):
            raise ValueError(
                f"points must have shape ({self.GDIM}, n) with n positive, got "
                f"{points.shape}"
            )
        count = points.shape[1]
        charges = np.array(self.charges, dtype=np.float64)
        bright = np.array(self.bright, dtype=np.bool_)
        for name, array in (("charges", charges), ("bright", bright)):
            if array.shape != (count,):
                raise ValueError(
                    f"{name} must have shape ({count},), one value per light, got "
                    f"{array.shape}"
                )

        for name, array in (
            ("points", points),
            ("charges", charges),
            ("bright", bright),
        ):
            array.flags.writeable = False
            object.__setattr__(self, name, array)

    @property
    def count(self) -> int:
        """The number of lights."""
        return int(self.points.shape[1])
