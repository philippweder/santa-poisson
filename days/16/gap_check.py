import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import pyvista
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class GapCheck:
    """
    The check of the picture: neighbouring isosurfaces are apart on the grid.

    The picture shows nested translucent surfaces, and it shows them as
    separate only where the grid resolves the gap between neighbours. Where the
    potential changes fast, near the bright lights, neighbouring levels are close, and
    a gap below a fraction of the grid spacing is one the grid places only roughly: the
    two meshes cross the same cells. ``run`` measures
    the gap between every two neighbouring surfaces and raises if the smallest is below
    ``MIN_GAP`` grid spacings, naming the two levels.

    The gap of two surfaces is the smaller of two distances: from the vertices of one
    mesh to the other mesh, the closest point on its triangles, and the other way
    round. It is a distance between two points of the meshes, so it is never below the
    distance between the meshes, and two meshes whose gap is below ``MIN_GAP`` are at
    least that close. It exceeds the distance between the meshes where the closest
    points do not lie at a vertex, by at most the longest edge of a triangle of either
    mesh, which is within a cell diagonal. A pass is therefore not a bound: surfaces can
    come nearer than ``MIN_GAP`` at one place and pass, by less than that edge. On two
    smooth surfaces the gap is found close to their distance.

    Only neighbouring levels are compared. The potential is continuous, so a segment
    from a point of the surface at one level to a point of the surface two levels
    away crosses the surface of the level between, and the distance of the two
    surfaces is at least the sum of the distances to the middle one: the closest pair
    of surfaces is a neighbouring pair. That is exact for the level sets. The meshes
    of marching cubes follow them to within a fraction of a spacing, and for them it
    holds to that.

    This is a check of the grid and the levels and not of the solver: ``eps`` does not
    enter it. It can fail a right run, and that is its purpose: a number of levels, a
    grid or a set of lights that the picture cannot bear. Which values those are
    depends on the lights, so ``Parameters`` of the script cannot refuse them
    beforehand: it bounds ``levels`` and ``grid_points`` only by what the scene and the
    run time bear.
    """

    MIN_SURFACES: ClassVar[int] = 2
    """The fewest surfaces, which one gap needs."""

    MIN_GAP: ClassVar[float] = 0.25
    """
    The smallest gap allowed, in grid spacings; a heuristic.

    A choice for the picture: at the default grid a quarter of a spacing is a few pixels
    of the preview or fewer, too close to tell two shells apart.
    """

    surfaces: list[pyvista.PolyData]
    """The isosurfaces, one triangle mesh per level, from the highest level down."""

    potentials: NDArray[np.float64]
    """The potential of each surface, shape ``(len(surfaces),)``."""

    spacing: float
    """The distance between neighbouring grid points, which the gap is measured in."""

    @dataclass(frozen=True, slots=True, kw_only=True)
    class Result:
        """The outcome of the gap check."""

        smallest: float
        """The smallest gap between neighbouring surfaces, in grid spacings."""

        allowed: float
        """The smallest gap that the check allows, in grid spacings."""

    def __post_init__(self) -> None:
        """
        Refuse surfaces that cannot be compared.

        :raises ValueError: If there are fewer than ``MIN_SURFACES`` surfaces,
            ``potentials`` does not have one value per surface, a surface has no
            point, or ``spacing`` is not finite and positive.
        """
        if len(self.surfaces) < self.MIN_SURFACES:
            raise ValueError(
                f"need at least {self.MIN_SURFACES} surfaces, got {len(self.surfaces)}"
            )
        if self.potentials.shape != (len(self.surfaces),):
            raise ValueError(
                f"potentials must have shape ({len(self.surfaces)},), one value per "
                f"surface, got {self.potentials.shape}"
            )
        if any(surface.n_points == 0 for surface in self.surfaces):
            raise ValueError("a surface has no point")
        # Written as a negation, so that a NaN spacing is refused too.
        if not (math.isfinite(self.spacing) and self.spacing > 0.0):
            raise ValueError(f"spacing must be finite and positive, got {self.spacing}")

    @staticmethod
    def gap(first: pyvista.PolyData, second: pyvista.PolyData) -> float:
        """
        Return the smallest distance from a vertex of one mesh to the other mesh.

        :param first: A triangle mesh with at least one point.
        :param second: A triangle mesh with at least one point.
        :returns: The smaller of the two directed distances, in the units of the points.
        """
        distances = []
        for source, target in ((first, second), (second, first)):
            _, closest = target.find_closest_cell(
                source.points, return_closest_point=True
            )
            distances.append(
                float(np.min(np.linalg.norm(source.points - closest, axis=1)))
            )
        return min(distances)

    def run(self) -> Result:
        """
        Measure the gap between every two neighbouring surfaces.

        :returns: The smallest gap and the allowed one, in grid spacings.
        :raises RuntimeError: If the smallest gap is not at least ``MIN_GAP``; a NaN
            fails too.
        """
        gaps = [
            self.gap(upper, lower) / self.spacing
            for upper, lower in zip(self.surfaces[:-1], self.surfaces[1:], strict=True)
        ]
        worst = int(np.argmin(gaps))
        smallest = gaps[worst]
        # Written as a negation, so that a NaN gap fails.
        if not smallest >= self.MIN_GAP:
            raise RuntimeError(
                f"isosurface gap check failed: the isosurfaces {worst + 1} and "
                f"{worst + 2}, at the potentials {self.potentials[worst]:.4f} and "
                f"{self.potentials[worst + 1]:.4f}, come within {smallest:.3f} grid "
                f"spacings of each other, and the least allowed is {self.MIN_GAP:g}; "
                "use fewer levels or a finer grid"
            )
        return self.Result(smallest=smallest, allowed=self.MIN_GAP)
