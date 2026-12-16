"""Find the potential of 100,000 lights on a Christmas tree by the multipole method."""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import tyro

from advent.export.scene_exporter import SceneExporter
from advent.solids.tree import Tree
from exactness_check import ExactnessCheck
from gap_check import GapCheck
from gauss_check import GaussCheck
from glow_scene import GlowScene
from laplace_fmm import LaplaceFmm
from light_scatterer import LightScatterer
from placement_check import PlacementCheck
from potential_grid import PotentialGrid

logger = logging.getLogger(__name__)
"""The logger of this script."""


@dataclass(frozen=True, slots=True, kw_only=True)
class Parameters:
    """The parameters of one run of this script."""

    MIN_LIGHTS: ClassVar[int] = 50_000
    """
    The fewest lights, a heuristic: half the default.

    With fewer, the bright lights hold more charge and the grid cube cuts the outer
    surfaces open, unseen by any check. None was open here, for twelve seeds.
    """

    MAX_LIGHTS: ClassVar[int] = 1_000_000
    """The most lights, a heuristic: ten times the default, which the run time bears."""

    MIN_SIZE: ClassVar[float] = 0.02
    """The smallest mesh size of the tree, a heuristic: finer meshes only cost time."""

    MAX_SIZE: ClassVar[float] = 0.1
    """The largest mesh size, a third of the radius of the lowest cone; a heuristic."""

    MAX_GRID_POINTS: ClassVar[int] = 160
    """The most grid points along a side, a heuristic: run time grows as the cube."""

    MAX_SPHERE_NODES: ClassVar[int] = 512
    """The most nodes along each angle of the Gauss check, a heuristic of run time."""

    MAX_SPHERE_RADIUS: ClassVar[float] = 10.0
    """
    The largest radius of the sphere of the Gauss check, a heuristic: ten tree heights.

    The weights of the quadrature hold the square of the radius, which overflows a
    float for a radius of about ``1e154``; a sphere that holds the tree needs no more.
    """

    output_dir: Path = Path(__file__).resolve().parent / "output"
    """The folder the scene and its preview are written to."""

    lights: int = 100_000
    """The number of lights, the point charges."""

    size: float = 0.03
    """The target edge length of the surface mesh of the tree, with its height 1."""

    grid_points: int = 96
    """The number of grid points along each side of the cube of the potential."""

    eps: float = 1e-6
    """The relative precision requested of the multipole method."""

    levels: int = 5
    """The number of isosurfaces."""

    sphere_radius: float = 0.7
    """The radius of the sphere of the Gauss check, around the middle of the tree."""

    polar_nodes: int = 32
    """The number of Gauss-Legendre nodes of the Gauss check, in the polar angle."""

    azimuth_nodes: int = 64
    """The number of equal steps of the azimuth in the Gauss check."""

    seed: int = 16
    """The seed of every random choice, so that a run is the same each time."""

    def __post_init__(self) -> None:
        """
        Refuse values for which a check could fail a right run or pass a wrong one.

        :raises ValueError: If ``lights``, ``size``, ``grid_points``, a node count,
            ``levels`` or ``sphere_radius`` is outside its range, ``eps`` is outside the
            range of ``LaplaceFmm``, or the sphere of the Gauss check has a quadrature
            bound above the largest allowed.
        """
        if self.lights < self.MIN_LIGHTS:
            raise ValueError(
                f"lights must be at least {self.MIN_LIGHTS}, got {self.lights}: with "
                "fewer, the top face of the grid cube cuts the outer isosurfaces open"
            )
        if not self.lights <= self.MAX_LIGHTS:
            raise ValueError(
                f"lights must be at most {self.MAX_LIGHTS}, got {self.lights}"
            )
        if not self.MIN_SIZE <= self.size <= self.MAX_SIZE:
            raise ValueError(
                f"size must be in [{self.MIN_SIZE}, {self.MAX_SIZE}], got {self.size}"
            )
        if not LaplaceFmm.MIN_EPS <= self.eps <= LaplaceFmm.MAX_EPS:
            raise ValueError(
                f"eps must be in [{LaplaceFmm.MIN_EPS:g}, {LaplaceFmm.MAX_EPS:g}] for "
                f"the exactness and Gauss checks to be valid, got {self.eps}"
            )
        if not 1 <= self.polar_nodes <= self.MAX_SPHERE_NODES:
            raise ValueError(
                f"polar_nodes must be in [1, {self.MAX_SPHERE_NODES}], got "
                f"{self.polar_nodes}"
            )
        if not 1 <= self.azimuth_nodes <= self.MAX_SPHERE_NODES:
            raise ValueError(
                f"azimuth_nodes must be in [1, {self.MAX_SPHERE_NODES}], got "
                f"{self.azimuth_nodes}"
            )
        if not PotentialGrid.MIN_POINTS <= self.grid_points <= self.MAX_GRID_POINTS:
            raise ValueError(
                f"grid_points must be in [{PotentialGrid.MIN_POINTS}, "
                f"{self.MAX_GRID_POINTS}], got {self.grid_points}"
            )
        if not self.sphere_radius <= self.MAX_SPHERE_RADIUS:
            raise ValueError(
                f"sphere_radius must be at most {self.MAX_SPHERE_RADIUS:g} for the "
                f"Gauss check, got {self.sphere_radius}"
            )
        bound = GaussCheck.quadrature_bound(
            radius=self.sphere_radius,
            polar_nodes=self.polar_nodes,
            azimuth_nodes=self.azimuth_nodes,
        )
        if not bound <= GaussCheck.MAX_QUADRATURE_BOUND:
            raise ValueError(
                f"the Gauss check's quadrature bound is {bound:.3e} for sphere_radius "
                f"{self.sphere_radius}, polar_nodes {self.polar_nodes} and "
                f"azimuth_nodes {self.azimuth_nodes}, above the largest allowed "
                f"{GaussCheck.MAX_QUADRATURE_BOUND:g}"
            )
        if (
            type(self.levels) is not int
            or not GlowScene.MIN_LEVELS <= self.levels <= GlowScene.MAX_LEVELS
        ):
            raise ValueError(
                f"levels must be an integer from {GlowScene.MIN_LEVELS} to "
                f"{GlowScene.MAX_LEVELS}, got {self.levels}"
            )


def main(params: Parameters) -> None:
    """
    Scatter the lights, find their potential and save the scene.

    The exactness check, the Gauss check, the check of the placement of the lights and
    the check of the gaps between the isosurfaces run, in that order, before any file is
    written, and a failure of one stops the run.

    :param params: The parameters of the run.
    :raises RuntimeError: If a check fails.
    """
    logger.info("running with %s", params)

    tree = Tree()
    surface = tree.surface(size=params.size)
    lights = LightScatterer(
        surface=surface,
        count=params.lights,
        seed=params.seed,
        star_floor=1.0 - tree.star_height,
    ).scatter()
    logger.info(
        "%d lights, %d bright, total charge %.6f",
        lights.count,
        int(lights.bright.sum()),
        float(lights.charges.sum()),
    )

    grid = PotentialGrid(points_per_axis=params.grid_points)
    nodes = grid.nodes()
    fmm = LaplaceFmm(lights=lights, eps=params.eps)
    values = fmm.potential(nodes)
    logger.info(
        "potential on %d grid points: from %.4f to %.4f",
        nodes.shape[1],
        values.min(),
        values.max(),
    )

    exactness = ExactnessCheck(
        lights=lights, targets=nodes, values=values, eps=params.eps, seed=params.seed
    ).run()
    logger.info(
        "exactness check passed: relative error %.3e of %.3e allowed",
        exactness.error,
        exactness.allowed,
    )

    gauss = GaussCheck(
        lights=lights,
        eps=params.eps,
        radius=params.sphere_radius,
        polar_nodes=params.polar_nodes,
        azimuth_nodes=params.azimuth_nodes,
    ).run()
    logger.info(
        "Gauss check passed: flux %.9f, minus the charge %.9f, relative error %.3e of "
        "%.3e allowed",
        gauss.flux,
        -gauss.charge,
        gauss.error,
        gauss.allowed,
    )

    placement = PlacementCheck(
        lights=lights, surface=surface, offset=LightScatterer.OFFSET
    ).run()
    logger.info(
        "placement check passed: smallest charge %.3e, distance error %.3e of %.3e "
        "allowed",
        placement.smallest_charge,
        placement.distance_error,
        placement.allowed,
    )

    reference = fmm.mean_over(surface)
    logger.info("mean potential on the tree: %.6f", reference)

    scene = GlowScene(
        surface=surface,
        grid=grid,
        values=values,
        lights=lights,
        reference=reference,
        levels=params.levels,
        seed=params.seed,
    )
    surfaces = scene.surfaces()
    gap = GapCheck(
        surfaces=surfaces, potentials=scene.level_values, spacing=grid.spacing
    ).run()
    logger.info(
        "isosurface gap check passed: smallest gap %.3f grid spacings, %.3f allowed",
        gap.smallest,
        gap.allowed,
    )

    plotter = scene.plotter(surfaces)
    exporter = SceneExporter(output_dir=params.output_dir)
    try:
        exporter.screenshot(plotter, name="preview.png")
        exporter.scene(plotter, name="scene.html")
    finally:
        plotter.close()


if __name__ == "__main__":
    main(tyro.cli(Parameters))
