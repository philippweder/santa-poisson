from abc import ABC, abstractmethod

import jax

jax.config.update("jax_enable_x64", True)


class BoundaryData(ABC):
    """
    The boundary data ``g`` of the Dirichlet problem ``Δu = 0``, ``u = g`` on the edge.

    The data is a function of the plane, so that the walk can read it at any point of
    the boundary. A subclass is frozen and hashable, since ``jax.jit`` keeps it as a
    static argument.
    """

    @abstractmethod
    def values(self, points: jax.Array) -> jax.Array:
        """
        Return the data at ``points``, written in ``jax.numpy`` so that it traces.

        :param points: The points, shape ``(..., 2)``.
        :returns: The values, shape ``points.shape[:-1]``.
        """
        raise NotImplementedError
