import math
from dataclasses import dataclass
from typing import ClassVar, Self

import dolfinx.fem
import dolfinx.mesh
import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class KnitCoefficient:
    """
    The coefficient of the sweater: knit stitches that are each ``high`` or ``low``.

    One period is the unit square, split into a grid of ``g`` by ``g`` stitches. A
    stitch is a block of ``cells_per_stitch`` by ``cells_per_stitch`` mesh squares,
    and a mesh of several periods repeats the pattern. So the coefficient is
    piecewise constant on mesh cells, and its jumps lie on mesh lines.

    ``function`` is the one place where the coefficient is defined: the cell problem,
    the fine problem and the figure all read the values it returns.
    """

    MOTIF: ClassVar[tuple[str, ...]] = (
        "............",
        ".....XX.....",
        "..X..XX..X..",
        "...X.XX.X...",
        "....XXXX....",
        ".XXXXXXXXXX.",
        ".XXXXXXXXXX.",
        "....XXXX....",
        "...X.XX.X...",
        "..X..XX..X..",
        ".....XX.....",
        "............",
    )
    """
    The pixel snowflake, 12 by 12 stitches; ``X`` is a high stitch.

    It is symmetric under both reflections and the transposition, and a blank border
    keeps the tips of neighbouring snowflakes apart.
    """

    PATTERN_NDIM: ClassVar[int] = 2
    """The number of axes of a pattern: a table of stitches."""

    pattern: NDArray[np.bool_]
    """The stitches of one period, shape ``(g, g)``; true where the stitch is high."""

    low: float
    """The value of the coefficient on a low stitch."""

    high: float
    """The value of the coefficient on a high stitch."""

    cells_per_stitch: int
    """The side of a stitch in squares of the mesh of the period."""

    def __post_init__(self) -> None:
        """
        Refuse a pattern, values or a stitch size that cannot define a coefficient.

        :raises ValueError: If ``pattern`` is not a square boolean array, if ``low`` or
            ``high`` is not finite and positive, or if ``cells_per_stitch`` is below 1.
        """
        if (
            self.pattern.ndim != self.PATTERN_NDIM
            or self.pattern.shape[0] != self.pattern.shape[1]
            or self.pattern.dtype != np.bool_
            or self.pattern.size == 0
        ):
            raise ValueError(
                "pattern must be a square boolean array, got shape "
                f"{self.pattern.shape} and dtype {self.pattern.dtype}"
            )
        for name, value in (("low", self.low), ("high", self.high)):
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(f"{name} must be finite and positive, got {value}")
        if self.cells_per_stitch < 1:
            raise ValueError(
                f"cells_per_stitch must be at least 1, got {self.cells_per_stitch}"
            )

    @classmethod
    def snowflake(
        cls, *, stitches: int, low: float, high: float, cells_per_stitch: int
    ) -> Self:
        """
        Return the coefficient with the snowflake on the background.

        The snowflake is ``MOTIF`` resampled to a square grid by nearest neighbour;
        the motif is the whole of a grid of 12. A count of 2 or more that is not a
        multiple of 12 loses the reflection symmetry of the motif and keeps the
        transposition one.

        :param stitches: The number of stitches along a side of the period.
        :param low: The value on the background.
        :param high: The value on the snowflake.
        :param cells_per_stitch: The side of a stitch in mesh squares.
        :returns: The coefficient.
        :raises ValueError: If ``stitches`` is below 1.
        """
        if stitches < 1:
            raise ValueError(f"stitches must be at least 1, got {stitches}")

        motif = np.array([[char == "X" for char in row] for row in cls.MOTIF])
        index = np.arange(stitches) * motif.shape[0] // stitches
        return cls(
            pattern=motif[np.ix_(index, index)],
            low=low,
            high=high,
            cells_per_stitch=cells_per_stitch,
        )

    @classmethod
    def laminate(
        cls, *, stitches: int, low: float, high: float, cells_per_stitch: int
    ) -> Self:
        """
        Return the coefficient of alternating columns, which depends on ``x`` only.

        The columns are numbered from 0 along the first axis, and the even ones take
        the upper value. The interfaces lie at multiples of
        ``cells_per_stitch`` squares.

        :param stitches: The number of stitches along a side of the period.
        :param low: The value on the low columns.
        :param high: The value on the high columns.
        :param cells_per_stitch: The side of a stitch in mesh squares.
        :returns: The coefficient.
        :raises ValueError: If ``stitches`` is below 1.
        """
        if stitches < 1:
            raise ValueError(f"stitches must be at least 1, got {stitches}")

        columns = np.arange(stitches) % 2 == 0
        return cls(
            pattern=np.repeat(columns[:, np.newaxis], stitches, axis=1),
            low=low,
            high=high,
            cells_per_stitch=cells_per_stitch,
        )

    @property
    def stitches(self) -> int:
        """The number of stitches along a side of the period."""
        return int(self.pattern.shape[0])

    @property
    def cells(self) -> int:
        """The number of mesh squares along a side of the period."""
        return self.stitches * self.cells_per_stitch

    def function(
        self, mesh: dolfinx.mesh.Mesh, *, periods: int
    ) -> dolfinx.fem.Function:
        """
        Return the coefficient on ``mesh``, a cell repeated ``periods`` times a side.

        ``mesh`` is the unit square split into ``periods * cells`` squares along a
        side, each into two triangles, so the coefficient is ``a(x / ε)`` with
        ``ε = 1 / periods``. A triangle lies inside one square, and its midpoint, which
        decides the stitch, is never on a border between stitches.

        :param mesh: The mesh of the unit square.
        :param periods: The number of periods along a side, ``1 / ε``.
        :returns: The coefficient in discontinuous P0, one value per triangle.
        :raises ValueError: If ``mesh`` does not have ``2 (periods * cells)^2``
            triangles, so that the stitches would not line up with the squares.
        """
        dim = mesh.topology.dim
        triangles = np.arange(mesh.topology.index_map(dim).size_local)
        squares = periods * self.cells
        if triangles.size != 2 * squares**2:
            raise ValueError(
                f"the mesh must have {2 * squares**2} triangles, got {triangles.size}"
            )

        midpoints = dolfinx.mesh.compute_midpoints(mesh, dim, triangles)
        square = np.floor(midpoints[:, :2] * squares).astype(np.int64) % self.cells
        stitch = square // self.cells_per_stitch
        high = self.pattern[stitch[:, 0], stitch[:, 1]]

        space = dolfinx.fem.functionspace(mesh, ("DG", 0))
        function = dolfinx.fem.Function(space)
        function.x.array[space.dofmap.list[:, 0]] = np.where(high, self.high, self.low)
        return function
