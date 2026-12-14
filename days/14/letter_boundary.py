from dataclasses import dataclass
from typing import ClassVar, Self

import jax
import jax.numpy as jnp
import numpy as np
import shapely
from numpy.typing import NDArray

from advent.shapes.shape import Shape

jax.config.update("jax_enable_x64", True)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class LetterBoundary:
    """
    The boundary of one planar region as segments, and the distance to it.

    Every ring of the region is there, the outer one and the holes. The distance is
    computed by a point-to-segment projection on all segments at once, in ``jax``, with
    no mesh. The class compares by identity, which makes it hashable although it holds
    an array, so that ``jax.jit`` can keep it as a static argument.
    """

    SEGMENT_SHAPE: ClassVar[tuple[int, int]] = (2, 2)
    """The shape of one segment: its start and its end, each with ``x`` and ``y``."""

    segments: jax.Array
    """The segments, shape ``(S, 2, 2)``."""

    def __post_init__(self) -> None:
        """
        Refuse segments of the wrong shape, and segments of length zero.

        A zero-length segment makes the projection divide by zero.

        :raises ValueError: If ``segments`` does not have shape ``(S, 2, 2)`` with at
            least one segment, or one of them has length zero.
        """
        shape = tuple(self.segments.shape)
        if (
            len(shape) != 1 + len(self.SEGMENT_SHAPE)
            or shape[0] < 1
            or shape[1:] != self.SEGMENT_SHAPE
        ):
            raise ValueError(f"segments must have shape (S, 2, 2), got {shape}")
        edge = self.segments[:, 1] - self.segments[:, 0]
        # Written as a negation, so that a NaN coordinate is refused too.
        if not bool(jnp.all(jnp.sum(edge * edge, axis=-1) > 0.0)):
            raise ValueError("a segment has length zero, or a coordinate is NaN")

    @classmethod
    def from_shape(cls, shape: Shape) -> Self:
        """
        Return the boundary of a region: every ring, split into its segments.

        :param shape: The region.
        :returns: The boundary, with one segment for each side of each ring.
        """
        polygon = shape.polygon
        rings = (polygon.exterior, *polygon.interiors)
        segments: list[NDArray[np.float64]] = []
        for ring in rings:
            corners = shapely.get_coordinates(ring)
            segments.append(np.stack([corners[:-1], corners[1:]], axis=1))
        return cls(segments=jnp.asarray(np.concatenate(segments), dtype=jnp.float64))

    def closest(self, point: jax.Array) -> tuple[jax.Array, jax.Array]:
        """
        Return the distance of a place to the boundary, and the nearest boundary place.

        Each segment ``[a, b]`` gives the foot ``a + t (b - a)`` with
        ``t = clip((p - a) · (b - a) / |b - a|², 0, 1)``, where ``p`` is ``point``.
        The foot is the place of the segment nearest to ``p``. The distance is the
        smallest of the distances to the feet. It is unsigned: the caller keeps ``p``
        inside the region.

        :param point: The point, shape ``(2,)``.
        :returns: The distance, shape ``()``, and the nearest place, shape ``(2,)``.
        """
        start = self.segments[:, 0]
        edge = self.segments[:, 1] - start
        along = jnp.sum((point - start) * edge, axis=-1) / jnp.sum(edge * edge, axis=-1)
        foot = start + jnp.clip(along, 0.0, 1.0)[:, None] * edge
        squared = jnp.sum((point - foot) ** 2, axis=-1)
        nearest = jnp.argmin(squared)
        return jnp.sqrt(squared[nearest]), foot[nearest]
