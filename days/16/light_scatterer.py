import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import pyvista
from numpy.typing import NDArray

from advent.solids.surface_mesh import SurfaceMesh
from lights import Lights


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class LightScatterer:
    """
    Scatter lights at random over the surface of the tree and give them charges.

    A triangle is drawn with the probability of its share of the area, then a point
    uniform in it, so the feet of the lights are uniform on the surface. Each light is
    the foot moved along the normal of its triangle, outward, by ``OFFSET``. At a
    concave crease, where two faces meet at less than a right angle, a light can land
    inside the tree or closer to another face than the offset, so a light whose
    distance to the surface, found by the closest point on the mesh, is below the
    offset by more than ``OFFSET_TOLERANCE`` of it is drawn again, round after round
    until none is left. This keeps every light outside, at its stated offset from the
    surface to within ``OFFSET_TOLERANCE``. The lights over the crease get a slightly
    lower density, which the picture does not show.

    A light is on the star if the height of its foot is above ``star_floor`` by at
    least ``STAR_MARGIN``. The margin leaves out the lights on the flat top of the
    highest cone around the stem, whose feet lie at the height of the floor up to the
    rounding of the mesh. ``BRIGHT_COUNT`` of the lights on the star, chosen at random,
    carry ``BRIGHT_RATIO`` times the charge of the others. The charges are scaled to
    sum to 1, so the total charge is a plain number.
    """

    OFFSET: ClassVar[float] = 1e-3
    """The distance of a light from the surface, along the normal, in tree heights."""

    OFFSET_TOLERANCE: ClassVar[float] = 1e-6
    """
    The largest relative shortfall of the distance to the surface below ``OFFSET``.

    A heuristic: far above the rounding of the closest-point search, which is a
    few units of the unit roundoff of the coordinates.
    """

    STAR_MARGIN: ClassVar[float] = 1e-6
    """
    The height of a foot above ``star_floor`` that makes a light a light of the star.

    A heuristic: the mesh puts the top of the highest cone at the floor up to the
    rounding of the coordinates, and the next vertices are a mesh size above it.
    """

    BRIGHT_COUNT: ClassVar[int] = 48
    """The number of bright lights, a few dozen, all on the star."""

    BRIGHT_RATIO: ClassVar[float] = 200.0
    """The charge of a bright light over that of the others; a choice for the look."""

    MAX_ROUNDS: ClassVar[int] = 20
    """
    The most rounds of drawing again before the scatter is given up; a heuristic.

    Only the lights near a concave crease are refused, a small share, so the number
    left falls by that share per round. Reaching the cap raises.
    """

    surface: SurfaceMesh
    """The closed triangle mesh of the tree, with outward normals."""

    count: int
    """The number of lights."""

    seed: int
    """The seed of the random generator, so that a run draws the same lights."""

    star_floor: float
    """The height above which the surface belongs to the star."""

    def __post_init__(self) -> None:
        """
        Refuse a count, a seed or a floor that cannot be used.

        :raises ValueError: If ``count`` is not an integer of at least 1, ``seed`` is
            not an integer, or ``star_floor`` is not finite.
        """
        if type(self.count) is not int or self.count < 1:
            raise ValueError(
                f"count must be an integer of at least 1, got {self.count}"
            )
        if type(self.seed) is not int:
            raise ValueError(f"seed must be an integer, got {self.seed}")
        if not math.isfinite(self.star_floor):
            raise ValueError(f"star_floor must be finite, got {self.star_floor}")

    def scatter(self) -> Lights:
        """
        Draw the lights, redraw those too close to the surface, and set the charges.

        :returns: The lights, with charges that sum to 1.
        :raises RuntimeError: If lights are still refused after ``MAX_ROUNDS`` rounds.
        :raises ValueError: If fewer than ``BRIGHT_COUNT`` lights are on the star.
        """
        rng = np.random.default_rng(self.seed)
        mesh = pyvista.PolyData.from_regular_faces(
            self.surface.points.T, self.surface.triangles
        )
        feet = np.empty((self.count, 3))
        points = np.empty((self.count, 3))
        pending = np.arange(self.count)
        for _ in range(self.MAX_ROUNDS):
            new_feet, new_points = self._draw(rng, pending.size)
            _, closest = mesh.find_closest_cell(new_points, return_closest_point=True)
            distance = np.linalg.norm(new_points - closest, axis=1)
            kept = distance >= (1.0 - self.OFFSET_TOLERANCE) * self.OFFSET
            feet[pending[kept]] = new_feet[kept]
            points[pending[kept]] = new_points[kept]
            pending = pending[~kept]
            if pending.size == 0:
                break
        else:
            raise RuntimeError(
                f"{pending.size} of {self.count} lights are still closer to the "
                f"surface than {self.OFFSET:g} after {self.MAX_ROUNDS} rounds of "
                "drawing again"
            )

        on_star = np.flatnonzero(feet[:, 2] >= self.star_floor + self.STAR_MARGIN)
        if on_star.size < self.BRIGHT_COUNT:
            raise ValueError(
                f"{on_star.size} of {self.count} lights are on the star, fewer than "
                f"the {self.BRIGHT_COUNT} bright ones; use more lights"
            )
        bright = np.zeros(self.count, dtype=np.bool_)
        bright[rng.choice(on_star, size=self.BRIGHT_COUNT, replace=False)] = True

        relative = np.where(bright, self.BRIGHT_RATIO, 1.0)
        return Lights(points=points.T, charges=relative / relative.sum(), bright=bright)

    def _draw(
        self, rng: np.random.Generator, count: int
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """
        Draw lights on the surface, area-weighted, and move them out by the offset.

        :param rng: The random generator; it is advanced.
        :param count: The number of lights to draw.
        :returns: The feet on the surface and the lights, both of shape ``(count, 3)``.
        """
        corners = self.surface.points.T[self.surface.triangles]
        edge_ab = corners[:, 1] - corners[:, 0]
        edge_ac = corners[:, 2] - corners[:, 0]
        # The length of the cross product is twice the area of the triangle.
        cross = np.cross(edge_ab, edge_ac)
        double_area = np.linalg.norm(cross, axis=1)

        chosen = rng.choice(
            len(double_area), size=count, p=double_area / double_area.sum()
        )
        # A point uniform in a triangle: a point uniform in the unit square, folded back
        # across the diagonal where it falls in the far half.
        weights = rng.random((count, 2))
        far_half = weights.sum(axis=1) > 1.0
        weights[far_half] = 1.0 - weights[far_half]

        feet = (
            corners[chosen, 0]
            + weights[:, :1] * edge_ab[chosen]
            + weights[:, 1:] * edge_ac[chosen]
        )
        normals = cross[chosen] / double_area[chosen, None]
        return feet, feet + self.OFFSET * normals
