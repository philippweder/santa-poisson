from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True, kw_only=True)
class PotentialGrid:
    """
    A regular grid of points in a cube around the tree, where the potential is found.

    The cube is centred on ``CENTRE``, at half the height of the tree, with sides of
    ``2 HALF_WIDTH``: it holds the whole tree, whose widest part has a radius of 0.3,
    and leaves room around it for the isosurfaces. The grid has ``points_per_axis``
    points along each side, the ends included, so the spacing is the same along all
    three axes.
    """

    CENTRE: ClassVar[tuple[float, float, float]] = (0.0, 0.0, 0.5)
    """The centre of the cube, on the axis of the tree at half its height."""

    HALF_WIDTH: ClassVar[float] = 0.6
    """Half the side of the cube, in heights of the tree."""

    MIN_POINTS: ClassVar[int] = 8
    """The fewest points along a side, a heuristic: below it no surface takes shape."""

    points_per_axis: int = 96
    """The number of grid points along each side of the cube."""

    def __post_init__(self) -> None:
        """
        Refuse a grid with too few points along a side.

        :raises ValueError: If ``points_per_axis`` is not an integer of at least
            ``MIN_POINTS``.
        """
        if (
            type(self.points_per_axis) is not int
            or self.points_per_axis < self.MIN_POINTS
        ):
            raise ValueError(
                f"points_per_axis must be an integer of at least {self.MIN_POINTS}, "
                f"got {self.points_per_axis}"
            )

    @property
    def spacing(self) -> float:
        """The distance between neighbouring grid points along an axis."""
        return 2.0 * self.HALF_WIDTH / (self.points_per_axis - 1)

    @property
    def origin(self) -> tuple[float, float, float]:
        """The grid point with the lowest coordinates on all three axes."""
        x, y, z = self.CENTRE
        return (x - self.HALF_WIDTH, y - self.HALF_WIDTH, z - self.HALF_WIDTH)

    def nodes(self) -> NDArray[np.float64]:
        """
        Return the grid points.

        The first coordinate runs fastest, as the points of a ``pyvista.ImageData``
        are ordered, so a vector of values at these points is one for its
        ``point_data`` as it stands.

        :returns: The points, shape ``(3, points_per_axis ** 3)``.
        """
        axes = [
            c + np.linspace(-self.HALF_WIDTH, self.HALF_WIDTH, self.points_per_axis)
            for c in self.CENTRE
        ]
        x, y, z = np.meshgrid(*axes, indexing="ij")
        return np.stack([x.ravel(order="F"), y.ravel(order="F"), z.ravel(order="F")])
