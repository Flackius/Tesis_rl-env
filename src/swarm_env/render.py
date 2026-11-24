"""Matplotlib views of a :class:`~swarm_env.world.SwarmWorld`.

* Top-down: each cell painted with its owner's colour (black = unexplored,
  grey = nobody's), or the idleness heat map with ``top_view="idleness"``.
  Also buildings, drone bodies, camera discs and radio links, and with
  anomalies on, the walkers and the base station (see ``WalkerMarks``).
* 3D: buildings at this episode's heights, drones at their altitude with a line
  to the ground, and the top of the camera band as a dashed outline.
* Metrics: explored and claimed share of the map, and mean speed.

Artists are created once and updated every frame, so the same object serves a
live window, a GIF, or ``env.render()``. Buildings are redrawn when a reset
changes the roof heights. Matplotlib is only imported when rendering.
"""

from __future__ import annotations

import numpy as np

from swarm_env.world import SwarmWorld

LAYOUTS = ("full", "top")
TOP_VIEWS = ("territory", "idleness")

_UNEXPLORED = (0.07, 0.07, 0.09, 1.0)
_UNCLAIMED = (0.86, 0.86, 0.86, 1.0)
_NOT_PATROLLABLE = (0.35, 0.35, 0.35, 1.0)
_AUTHORIZED = "tab:green"
_UNREPORTED = "darkorange"
_REPORTED = "red"
_EMPTY = np.empty((0, 2))


def drone_colors(n_drones: int) -> np.ndarray:
    """One distinct RGBA colour per drone, shared by every view."""
    import matplotlib.pyplot as plt

    cmap = plt.get_cmap("tab10" if n_drones <= 10 else "tab20")
    return np.array([cmap(i % cmap.N) for i in range(n_drones)])


def _structure_shade(height: float, ceiling: float) -> float:
    """Grey level for a building: taller reads darker."""
    ratio = min(height / max(ceiling, 1e-9), 1.0)
    return 0.78 - 0.5 * ratio


def _edge_colors(world: SwarmWorld) -> list[str]:
    """Red outline for drones whose last move was stopped by anything."""
    stopped = world.blocked | world.drone_blocked
    return ["red" if flag else "black" for flag in stopped]


class WorldRenderer:
    """Draws successive ticks of one world onto a reused figure.

    Args:
        world: the world to draw.
        layout: ``"full"`` (top-down + 3D + metrics) or ``"top"`` (top-down
            only, much cheaper to draw).
        title: optional prefix for the figure title, e.g. the policy name.
        top_view: ``"territory"`` or ``"idleness"`` for the top-down panel.
        figsize: figure size in inches; a sensible default per layout.
        dpi: figure resolution.
    """

    def __init__(
        self,
        world: SwarmWorld,
        layout: str = "full",
        title: str | None = None,
        top_view: str = "territory",
        figsize: tuple[float, float] | None = None,
        dpi: int = 100,
    ) -> None:
        if layout not in LAYOUTS:
            raise ValueError(f"layout must be one of {LAYOUTS}, got {layout!r}")
        if top_view not in TOP_VIEWS:
            raise ValueError(f"top_view must be one of {TOP_VIEWS}, got {top_view!r}")

        import matplotlib.pyplot as plt

        self.plt = plt
        self.world = world
        self.layout = layout
        self.title = title

        # Room for the extra title lines about anomalies.
        headroom = 0.06 if world.anomalies is not None else 0.0
        if layout == "full":
            self.figure = plt.figure(figsize=figsize or (13.0, 7.4), dpi=dpi)
            grid = self.figure.add_gridspec(
                2, 2, height_ratios=(3.0, 1.0), hspace=0.32, wspace=0.08
            )
            top_ax = self.figure.add_subplot(grid[0, 0])
            ax3d = self.figure.add_subplot(grid[0, 1], projection="3d")
            metrics_ax = self.figure.add_subplot(grid[1, :])
            self.figure.subplots_adjust(left=0.05, right=0.93, top=0.91 - headroom, bottom=0.08)
        else:
            self.figure, top_ax = plt.subplots(figsize=figsize or (9.0, 5.6), dpi=dpi)
            ax3d = None
            metrics_ax = None
            self.figure.subplots_adjust(left=0.07, right=0.95, top=0.88 - headroom, bottom=0.09)

        self.top = TopDownView(top_ax, world, mode=top_view)
        self.view3d = View3D(ax3d, world) if ax3d is not None else None
        self.metrics = MetricsView(metrics_ax, world) if metrics_ax is not None else None
        self._suptitle = self.figure.suptitle("", fontsize=11)
        self._shown = False
        self.update()

    # --- Public API -------------------------------------------------------

    def update(self) -> None:
        """Refresh every view from the current world state, without drawing."""
        self.top.update()
        if self.view3d is not None:
            self.view3d.update()
        if self.metrics is not None:
            self.metrics.update()

        m = self.world.metrics()
        prefix = f"{self.title}  |  " if self.title else ""
        text = (
            f"{prefix}{self.world.map.name}  |  "
            f"tick {m['tick']}/{self.world.config.max_ticks}  |  "
            f"explored {m['coverage_fraction'] * 100:.0f}%  |  "
            f"claimed {m['claimed_fraction'] * 100:.0f}%  |  "
            f"intrusion {m['intrusion_rate'] * 100:.0f}%  |  "
            f"speed {m['mean_speed']:.1f}"
        )
        if self.world.anomalies is not None:
            text += (
                f"\nintruders: {m['anomalies_arrived']} arrived, "
                f"{m['anomalies_detected']} detected, {m['anomalies_reported']} reported, "
                f"{m['watched_anomalies']}/{m['active_anomalies']} in view now"
            )
        self._suptitle.set_text(text)

    def draw(self, mode: str = "rgb_array") -> np.ndarray | None:
        """Update and render; returns an RGB array for ``"rgb_array"``."""
        self.update()

        if mode == "human":
            if not self._shown:
                self.plt.show(block=False)
                self._shown = True
            self.figure.canvas.draw_idle()
            self.plt.pause(0.001)
            return None

        return self.to_rgb()

    def to_rgb(self) -> np.ndarray:
        """Rasterise the figure as it currently stands."""
        self.figure.canvas.draw()
        buffer = np.asarray(self.figure.canvas.buffer_rgba())
        return buffer[..., :3].copy()

    def close(self) -> None:
        self.plt.close(self.figure)


class TopDownView:
    """Territory (or idleness) map with bodies, footprints and radio links."""

    def __init__(self, ax, world: SwarmWorld, mode: str = "territory") -> None:
        import matplotlib.pyplot as plt
        from matplotlib.collections import LineCollection
        from matplotlib.patches import Circle, Polygon

        self.ax = ax
        self.world = world
        self.mode = mode
        self.colors = drone_colors(world.n_drones)
        map_params = world.map
        extent = (0.0, map_params.width, 0.0, map_params.height)

        if mode == "territory":
            # Owned cells are drawn in a lightened drone colour, so the drones
            # themselves stay readable on top of their own ground.
            light = 0.55 * self.colors + 0.45
            light[:, 3] = 1.0
            self.palette = np.vstack([light, _UNEXPLORED, _UNCLAIMED, _NOT_PATROLLABLE])
            self.image = ax.imshow(
                self._territory_rgba(), origin="lower", extent=extent,
                interpolation="nearest", zorder=1,
            )
            title = (
                "top-down  ·  colour = territory owner  ·  black = unexplored  ·  "
                "red edge = blocked"
            )
        else:
            colormap = plt.get_cmap("magma").with_extremes(bad=_NOT_PATROLLABLE)
            self.image = ax.imshow(
                self._idleness().T, origin="lower", extent=extent, cmap=colormap,
                vmin=0.0, vmax=1.0, interpolation="nearest", zorder=1,
            )
            colorbar = ax.figure.colorbar(self.image, ax=ax, fraction=0.035, pad=0.02)
            colorbar.set_label("idleness (0 = just seen)", fontsize=8)
            colorbar.ax.tick_params(labelsize=7)
            title = "top-down  ·  idleness  ·  disc = camera footprint  ·  red edge = blocked"

        self.buildings = []
        for structure in map_params.structures:
            patch = Polygon(
                np.asarray(structure.points), closed=True, edgecolor="black",
                linewidth=0.6, zorder=2,
            )
            ax.add_patch(patch)
            self.buildings.append(patch)
        self._drawn_map = None
        self._refresh_buildings()

        self.footprints = []
        self.bodies = []
        for i in range(world.n_drones):
            footprint = Circle((0.0, 0.0), 1.0, alpha=0.14, linewidth=0.8,
                               color=self.colors[i], zorder=3)
            body = Circle((0.0, 0.0), max(world.config.drone_radius, 1e-6),
                          facecolor=self.colors[i], edgecolor="black",
                          linewidth=0.6, zorder=6)
            ax.add_patch(footprint)
            ax.add_patch(body)
            self.footprints.append(footprint)
            self.bodies.append(body)

        self.links = LineCollection([], colors="black", linewidths=0.7, alpha=0.45,
                                    linestyles="dotted", zorder=4)
        ax.add_collection(self.links)

        # Bodies are drawn at true scale, which is small on a large map; the
        # marker keeps each drone visible at any zoom.
        self.drones = ax.scatter(
            world.positions[:, 0], world.positions[:, 1], s=42,
            color=self.colors, linewidths=1.3, zorder=5,
        )
        self.labels = [
            ax.text(0.0, 0.0, "", fontsize=7, color="black", zorder=7, clip_on=True)
            for _ in range(world.n_drones)
        ]

        self.walkers = None
        if world.anomalies is not None:
            self.walkers = WalkerMarks(ax, world)
            title += (
                "\nsquare = authorized  ·  o = intruder not seen yet  ·  "
                "X = intruder seen (orange: base not told)  ·  line = its tracker"
            )

        ax.set_xlim(0.0, map_params.width)
        ax.set_ylim(0.0, map_params.height)
        ax.set_aspect("equal")
        ax.tick_params(labelsize=7)
        ax.set_title(title, fontsize=8)

    def _idleness(self) -> np.ndarray:
        grid = self.world.coverage
        return np.where(grid.patrollable, grid.normalized_idleness, np.nan)

    def _territory_rgba(self) -> np.ndarray:
        world = self.world
        grid = world.coverage
        n = world.n_drones
        index = world.owner_map().copy()
        index[index < 0] = n + 1  # explored, nobody's
        index[grid.visit_count == 0] = n  # unexplored
        index[~grid.patrollable] = n + 2  # under a building
        return self.palette[index].transpose(1, 0, 2)  # (col, row) -> (row, col)

    def _refresh_buildings(self) -> None:
        """Re-shade the footprints when a reset drew new roof heights."""
        if self.world.map is self._drawn_map:
            return
        ceiling = self.world.map.ceiling
        for patch, structure in zip(self.buildings, self.world.map.structures):
            shade = _structure_shade(structure.height, ceiling)
            patch.set_facecolor((shade, shade, shade))
        self._drawn_map = self.world.map

    def update(self) -> None:
        world = self.world
        positions = world.positions
        sensor = world.config.sensor

        self._refresh_buildings()
        if self.mode == "territory":
            self.image.set_data(self._territory_rgba())
        else:
            self.image.set_data(self._idleness().T)

        for i in range(world.n_drones):
            center = (float(positions[i, 0]), float(positions[i, 1]))
            radius = sensor.radius(float(positions[i, 2]))
            self.footprints[i].set_visible(radius > 0.0)
            self.footprints[i].center = center
            self.footprints[i].set_radius(max(radius, 1e-6))
            self.bodies[i].center = center

        self.links.set_segments([
            [positions[i, :2], positions[j, :2]]
            for i, neighbor_ids in enumerate(world.neighbors)
            for j in neighbor_ids
            if j > i  # each pair once
        ])

        self.drones.set_offsets(positions[:, :2])
        self.drones.set_edgecolors(_edge_colors(world))

        dx = 0.012 * world.map.width
        dy = 0.012 * world.map.height
        for i, label in enumerate(self.labels):
            label.set_position((positions[i, 0] + dx, positions[i, 1] + dy))
            label.set_text(f"{i}:{positions[i, 2]:.0f}")

        if self.walkers is not None:
            self.walkers.update()


class WalkerMarks:
    """Walkers and the base station on the top-down view.

    The dashed circle around the base is how far a drone flying at the best
    camera altitude can be and still reach it. A solid line joins each
    intruder to its tracker, in the tracker's colour, so handoffs show up as
    the line jumping to another drone.
    """

    def __init__(self, ax, world: SwarmWorld) -> None:
        from matplotlib.collections import LineCollection
        from matplotlib.patches import Circle

        self.world = world
        self.colors = drone_colors(world.n_drones)
        tracker = world.anomalies
        base = tracker.base_position

        drop = world.config.sensor.best_altitude - base[2]
        reach = np.sqrt(max(tracker.base_range**2 - drop**2, 0.0))
        ax.add_patch(Circle((base[0], base[1]), max(reach, 1e-6), fill=False,
                            linestyle="--", linewidth=0.8, edgecolor="black", zorder=4))
        ax.scatter([base[0]], [base[1]], marker="^", s=90, color="black", zorder=8)
        ax.text(base[0], base[1] - 0.035 * world.map.height, "base", fontsize=7,
                ha="center", va="top", zorder=8)

        self.authorized = ax.scatter([], [], marker="s", s=22, color=_AUTHORIZED,
                                     edgecolors="black", linewidths=0.5, zorder=7)
        self.unseen = ax.scatter([], [], marker="o", s=34, facecolors="none",
                                 edgecolors=_REPORTED, linewidths=1.1, zorder=7)
        self.seen = ax.scatter([], [], marker="X", s=60, edgecolors="black",
                               linewidths=0.5, zorder=8)
        self.tracks = LineCollection([], linewidths=1.6, zorder=5)
        ax.add_collection(self.tracks)

    def update(self) -> None:
        tracker = self.world.anomalies
        active = tracker.active
        intruder = active & tracker.anomalous
        seen = intruder & (tracker.first_seen >= 0)

        self.authorized.set_offsets(tracker.positions[active & ~tracker.anomalous])
        self.unseen.set_offsets(tracker.positions[intruder & ~seen])
        self.seen.set_offsets(tracker.positions[seen] if seen.any() else _EMPTY)
        reported = tracker.reported_at[seen] >= 0
        self.seen.set_facecolors([_REPORTED if flag else _UNREPORTED for flag in reported])

        followed = np.nonzero(intruder & (tracker.tracker >= 0))[0]
        drones = tracker.tracker[followed]
        self.tracks.set_segments([
            [self.world.positions[d, :2], tracker.positions[k]] for k, d in zip(followed, drones)
        ])
        self.tracks.set_color(self.colors[drones] if drones.size else "black")


class View3D:
    """Buildings at their roof heights and drones at their altitude."""

    _RING = np.linspace(0.0, 2.0 * np.pi, 48)

    def __init__(self, ax, world: SwarmWorld) -> None:
        from mpl_toolkits.mplot3d.art3d import Line3DCollection

        self.ax = ax
        self.world = world
        self.colors = drone_colors(world.n_drones)
        map_params = world.map
        width, height, ceiling = map_params.width, map_params.height, map_params.ceiling

        # mplot3d depth-sorts per collection, which hides drones behind
        # buildings they are actually in front of; a fixed order reads better.
        ax.computed_zorder = False

        self._buildings = None
        self._drawn_map = None
        self._refresh_buildings()

        band = world.config.sensor.max_scan_altitude
        if band < ceiling:
            ax.plot(
                [0.0, width, width, 0.0, 0.0], [0.0, 0.0, height, height, 0.0], [band] * 5,
                linestyle="--", linewidth=0.9, color="tab:green", alpha=0.8, zorder=2,
            )

        self.drops = Line3DCollection(self._drop_segments(), colors="0.35",
                                      linewidths=0.7, zorder=3)
        ax.add_collection3d(self.drops)

        self.rings = [
            ax.plot([], [], [], linewidth=0.9, color=self.colors[i], zorder=3)[0]
            for i in range(world.n_drones)
        ]

        positions = world.positions
        self.drones = ax.scatter(
            positions[:, 0], positions[:, 1], positions[:, 2], s=42,
            color=self.colors, depthshade=False, linewidths=0.9, zorder=4,
        )

        self.walkers = None
        if world.anomalies is not None:
            self.walkers = ax.scatter([], [], [], s=14, depthshade=False, zorder=3)

        ax.set_xlim(0.0, width)
        ax.set_ylim(0.0, height)
        ax.set_zlim(0.0, ceiling)
        ax.set_box_aspect((width, height, ceiling), zoom=1.2)
        ax.view_init(elev=28, azim=-60)
        ax.tick_params(labelsize=6)
        ax.set_xlabel("x", fontsize=7, labelpad=-2)
        ax.set_ylabel("y", fontsize=7, labelpad=-2)
        ax.set_zlabel("altitude", fontsize=7, labelpad=-2)
        ax.set_title("3D  ·  drag to rotate  ·  dashed = top of scanning band", fontsize=8)

    def _refresh_buildings(self) -> None:
        """Rebuild the prisms when a reset drew new roof heights."""
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection

        if self.world.map is self._drawn_map:
            return
        if self._buildings is not None:
            self._buildings.remove()
            self._buildings = None

        faces, face_colors = self._building_faces()
        if faces:
            self._buildings = Poly3DCollection(
                faces, facecolors=face_colors, edgecolors=(0.0, 0.0, 0.0, 0.35),
                linewidths=0.3, zorder=1,
            )
            self.ax.add_collection3d(self._buildings)
        self._drawn_map = self.world.map

    def _building_faces(self) -> tuple[list, list]:
        """Roof and wall faces of every structure, clipped to the ceiling."""
        map_params = self.world.map
        faces: list = []
        colors: list = []

        for structure in map_params.structures:
            roof = min(structure.height, map_params.ceiling)
            shade = _structure_shade(structure.height, map_params.ceiling)
            color = (shade, shade, shade, 0.6)
            points = structure.points

            faces.append([(x, y, roof) for x, y in points])
            colors.append(color)
            for k in range(len(points)):
                (x1, y1), (x2, y2) = points[k], points[(k + 1) % len(points)]
                faces.append([(x1, y1, 0.0), (x2, y2, 0.0), (x2, y2, roof), (x1, y1, roof)])
                colors.append(color)

        return faces, colors

    def _drop_segments(self) -> list:
        return [[(x, y, z), (x, y, 0.0)] for x, y, z in self.world.positions]

    def update(self) -> None:
        world = self.world
        positions = world.positions
        sensor = world.config.sensor
        map_params = world.map

        self._refresh_buildings()
        self.drops.set_segments(self._drop_segments())

        for i, ring in enumerate(self.rings):
            radius = sensor.radius(float(positions[i, 2]))
            ring.set_visible(radius > 0.0)
            # mplot3d does not clip to the axes box, so the ring is clipped here.
            xs = np.clip(positions[i, 0] + radius * np.cos(self._RING), 0.0, map_params.width)
            ys = np.clip(positions[i, 1] + radius * np.sin(self._RING), 0.0, map_params.height)
            ring.set_data_3d(xs, ys, np.zeros_like(xs))

        self.drones._offsets3d = (positions[:, 0], positions[:, 1], positions[:, 2])
        self.drones.set_edgecolor(_edge_colors(world))

        if self.walkers is not None:
            tracker = world.anomalies
            ground = tracker.positions[tracker.active]
            self.walkers._offsets3d = (ground[:, 0], ground[:, 1], np.zeros(len(ground)))
            anomalous = tracker.anomalous[tracker.active]
            self.walkers.set_color([_REPORTED if flag else _AUTHORIZED for flag in anomalous])


class MetricsView:
    """Explored and claimed share of the map, and mean speed, over the episode."""

    def __init__(self, ax, world: SwarmWorld) -> None:
        self.ax = ax
        self.world = world
        self.twin = ax.twinx()

        (self.explored_line,) = ax.plot([], [], color="tab:blue", linewidth=1.5,
                                        label="explored %")
        (self.claimed_line,) = ax.plot([], [], color="tab:purple", linewidth=1.3,
                                       linestyle="--", label="claimed %")
        (self.speed_line,) = self.twin.plot([], [], color="tab:orange", linewidth=1.2,
                                            label="mean speed")

        top_speed = float(np.linalg.norm(world.config.step_scale))
        ax.set_xlim(0, world.config.max_ticks)
        ax.set_ylim(0.0, 100.0)
        self.twin.set_ylim(0.0, 1.05 * top_speed)
        ax.set_xlabel("tick", fontsize=8)
        ax.set_ylabel("share of map (%)", fontsize=8)
        self.twin.set_ylabel("mean speed", fontsize=8, color="tab:orange")
        ax.tick_params(labelsize=7)
        self.twin.tick_params(labelsize=7)
        ax.grid(alpha=0.25)
        ax.legend(
            handles=[self.explored_line, self.claimed_line, self.speed_line],
            fontsize=7, loc="center right", framealpha=0.8,
        )

        self.ticks: list[int] = []
        self.explored: list[float] = []
        self.claimed: list[float] = []
        self.speed: list[float] = []

    def reset(self) -> None:
        for series in (self.ticks, self.explored, self.claimed, self.speed):
            series.clear()

    def update(self) -> None:
        tick = self.world.tick_count
        if self.ticks and tick < self.ticks[-1]:
            self.reset()  # the world started a new episode

        if not self.ticks or tick != self.ticks[-1]:
            m = self.world.metrics()
            self.ticks.append(tick)
            self.explored.append(m["coverage_fraction"] * 100.0)
            self.claimed.append(m["claimed_fraction"] * 100.0)
            self.speed.append(m["mean_speed"])

        self.explored_line.set_data(self.ticks, self.explored)
        self.claimed_line.set_data(self.ticks, self.claimed)
        self.speed_line.set_data(self.ticks, self.speed)
