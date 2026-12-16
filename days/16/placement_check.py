import math
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import pyvista

from advent.solids.surface_mesh import SurfaceMesh
from lights import Lights


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class PlacementCheck:
    """
    The check of what the lights impose: positive charges, outside at the offset.

    The picture is of the potential of positive charges that stand outside the tree.
    ``run`` measures, on the lights as they stand, that every charge is finite and
    positive, and that the signed distance of every light to the surface of the tree,
    negative inside and positive outside, is the offset ``offset`` up to
    ``DISTANCE_TOLERANCE`` of it. The signed distance is taken by vtk from a mesh built
    here from the surface, and not from the closest-point search that ``LightScatterer``
    uses to redraw its lights. A light placed inside the tree, on its surface or at
    another offset than the stated one is off by the whole offset or by a share of it,
    far above the tolerance. The check does not see the placement of the lights along
    the surface, which no condition of the picture depends on but the offset.

    Valid for any lights and any surface: the tolerance is relative to the offset, and
    ``LightScatterer`` keeps its lights within a tenth of this tolerance.
    """

    DISTANCE_TOLERANCE: ClassVar[float] = 1e-5
    """
    The largest relative difference of a signed distance from the offset; a heuristic.

    ``LightScatterer`` keeps a light within ``OFFSET_TOLERANCE`` of the offset, and
    the two vtk distance searches agree far more closely; this is ten times the first.
    """

    lights: Lights
    """The lights as they are given to the multipole method."""

    surface: SurfaceMesh
    """The closed triangle mesh of the tree, with outward normals."""

    offset: float
    """The distance the lights are meant to stand from the surface, outward."""

    @dataclass(frozen=True, slots=True, kw_only=True)
    class Result:
        """The outcome of the check."""

        smallest_charge: float
        """The smallest charge."""

        distance_error: float
        """The largest relative difference of a signed distance from the offset."""

        allowed: float
        """The largest relative difference that the check allows."""

    def __post_init__(self) -> None:
        """
        Refuse an offset that is not finite and positive.

        :raises ValueError: If ``offset`` is not finite and positive.
        """
        if not (math.isfinite(self.offset) and self.offset > 0.0):
            raise ValueError(f"offset must be finite and positive, got {self.offset}")

    def run(self) -> Result:
        """
        Measure the charges and the signed distances of the lights.

        :returns: The smallest charge, the largest relative distance error and the
            allowed one.
        :raises RuntimeError: If a charge is not finite and positive, or a light is not
            at the offset outside the surface within the tolerance; a NaN fails too.
        """
        charges = self.lights.charges
        unbounded = int(np.count_nonzero(~np.isfinite(charges)))
        smallest = float(np.min(charges))
        # Written as a negation, so that a NaN charge fails; infinity needs a test.
        if not (bool(np.all(np.isfinite(charges))) and smallest > 0.0):
            raise RuntimeError(
                f"placement check failed: the charges must be finite and positive, the "
                f"smallest is {smallest:.3e}, and {unbounded} of them are not finite"
            )

        mesh = pyvista.PolyData.from_regular_faces(
            self.surface.points.T, self.surface.triangles
        )
        signed = pyvista.PolyData(self.lights.points.T).compute_implicit_distance(mesh)[
            "implicit_distance"
        ]
        error = float(np.max(np.abs(signed - self.offset))) / self.offset
        # Written as a negation, so that a NaN distance fails.
        if not error <= self.DISTANCE_TOLERANCE:
            raise RuntimeError(
                f"placement check failed: a light is at a signed distance from the "
                f"surface that differs from the offset {self.offset:g} by a relative "
                f"{error:.3e}, the allowed difference is {self.DISTANCE_TOLERANCE:g}; "
                f"the signed distances run from {float(np.min(signed)):.3e} to "
                f"{float(np.max(signed)):.3e}, negative inside the tree"
            )
        return self.Result(
            smallest_charge=smallest,
            distance_error=error,
            allowed=self.DISTANCE_TOLERANCE,
        )
