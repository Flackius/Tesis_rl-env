"""Top-down renderer for a :class:`~swarm_env.world.SwarmWorld`.

Draws the idleness field as a heat map, the structures as footprints shaded by
height, and the drones with their sensor discs and communication links. The
third dimension is conveyed by colour (drone altitude) and by disc size (sensor
footprint, which grows with altitude).

Matplotlib is an optional dependency: this module is imported lazily, only when
something actually renders.
"""

from __future__ import annotations

import numpy as np

from swarm_env.world import SwarmWorld


class WorldRenderer:
    """Renders successive frames of one world onto a reused figure."""

    def __init__(self, world: SwarmWorld, figsize: tuple[float, float] = (9.0, 5.0), dpi: int = 100) -> None:
        import matplotlib.pyplot as plt

        self.world = world
        self.plt = plt
        self.figure, self.axes = plt.subplots(figsize=figsize, dpi=dpi)
        self._shown = False

    # --- Public API -------------------------------------------------------

    def draw(self, mode: str = "rgb_array") -> np.ndarray | None:
        """Render the current state; returns an RGB array for ``"rgb_array"``."""
        self._draw_frame()

        if mode == "human":
            if not self._shown:
                self.figure.show()
                self._shown = True
            self.figure.canvas.draw_idle()
            self.plt.pause(0.001)
            return None

        self.figure.canvas.draw()
        buffer = np.asarray(self.figure.canvas.buffer_rgba())
        return buffer[..., :3].copy()

    def close(self) -> None:
        self.plt.close(self.figure)

    # --- Drawing ----------------------------------------------------------

    def _draw_frame(self) -> None:
        world = self.world
        ax = self.axes
        ax.clear()

        map_params = world.map
        # Cells under a building hold no idleness; masking them stops them from
        # reading as freshly patrolled ground.
        idleness = np.where(
            world.coverage.patrollable, world.coverage.normalized_idleness, np.nan
        )
        colormap = self.plt.get_cmap("magma").with_extremes(bad=(0.35, 0.35, 0.35))
        # Grids are (col, row) = (x, y); imshow wants (row, col).
        ax.imshow(
            idleness.T,
            origin="lower",
            extent=(0.0, map_params.width, 0.0, map_params.height),
            cmap=colormap,
            vmin=0.0,
            vmax=1.0,
            interpolation="nearest",
            alpha=0.85,
        )

        self._draw_structures()
        self._draw_links()
        self._draw_drones()

        metrics = world.metrics()
        ax.set_title(
            f"{map_params.name} | tick {metrics['tick']} | "
            f"mean idleness {metrics['mean_idleness']:.1f} | "
            f"coverage {metrics['coverage_fraction'] * 100:.0f}% | "
            f"mean alt {metrics['mean_altitude']:.0f}",
            fontsize=10,
        )
        ax.set_xlim(0.0, map_params.width)
        ax.set_ylim(0.0, map_params.height)
        ax.set_aspect("equal")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        self.figure.tight_layout()

    def _draw_structures(self) -> None:
        from matplotlib.patches import Polygon

        ceiling = max(self.world.map.ceiling, 1e-9)
        for structure in self.world.map.structures:
            # Taller buildings read darker; infinite walls are fully opaque.
            ratio = min(structure.height / ceiling, 1.0)
            shade = 0.75 - 0.55 * ratio
            self.axes.add_patch(
                Polygon(
                    np.asarray(structure.points),
                    closed=True,
                    facecolor=(shade, shade, shade),
                    edgecolor="black",
                    linewidth=0.6,
                    zorder=2,
                )
            )

    def _draw_drones(self) -> None:
        from matplotlib.patches import Circle

        world = self.world
        sensor = world.config.sensor
        ceiling = max(world.map.ceiling, 1e-9)
        cmap = self.plt.get_cmap("cool")

        for i in range(world.n_drones):
            x, y, z = world.positions[i]
            color = cmap(min(z / ceiling, 1.0))

            radius = sensor.radius(z)
            if radius > 0.0:
                self.axes.add_patch(
                    Circle(
                        (x, y),
                        radius,
                        facecolor=color,
                        edgecolor="none",
                        alpha=0.18,
                        zorder=3,
                    )
                )

            self.axes.scatter(
                [x],
                [y],
                s=45,
                color=color,
                edgecolors="red" if world.blocked[i] else "black",
                linewidths=1.2,
                zorder=5,
            )
            self.axes.annotate(
                f"{i}:{z:.0f}",
                (x, y),
                textcoords="offset points",
                xytext=(6, 5),
                fontsize=7,
                color="white",
                zorder=6,
            )

    def _draw_links(self) -> None:
        world = self.world
        for i, neighbor_ids in enumerate(world.neighbors):
            for j in neighbor_ids:
                if j <= i:
                    continue  # draw each pair once
                xs = [world.positions[i, 0], world.positions[j, 0]]
                ys = [world.positions[i, 1], world.positions[j, 1]]
                self.axes.plot(xs, ys, color="cyan", linewidth=0.8, alpha=0.6, zorder=4)
