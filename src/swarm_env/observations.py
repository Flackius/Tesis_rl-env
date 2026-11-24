"""What one drone observes each tick.

Only local information goes in, following the Elixir rule that an algorithm
works with its own state and what the environment tells it:

* own position, velocity, camera state, and whether the last move was blocked;
* 7x7 windows around the drone of what it *believes* about the ground: cells
  not explored yet, its own cells, other drones' cells, idleness, and building
  heights. Beliefs come from its own camera plus what it heard over the radio;
* the nearest drones in its radio table, with how old that news is;
* with anomalies on: the nearest anomalies it knows about, and where the base
  station is and whether it has news the base has not acknowledged yet.

Everything goes into one flat float32 vector, so the policy is a plain MLP and
exports to ONNX as a single graph.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from swarm_env.world import SwarmWorld

#: Values per entry of the ``neighbors`` block, in order.
NEIGHBOR_FEATURES = (
    "direction_x",
    "direction_y",
    "direction_z",
    "distance",  # over the map diagonal
    "radio_closeness",  # 1 on top of the drone, 0 at the edge of radio range
    "contact",  # 1 when touching, 0 beyond three body widths
    "staleness",  # age of the news over max_idleness
    "present",
)

#: Values per entry of the ``anomalies`` block, in order.
ANOMALY_FEATURES = (
    "direction_x",  # horizontal, toward the last known position
    "direction_y",
    "distance",  # horizontal, over the map diagonal
    "in_view",  # that position is inside the drone's camera disc
    "responsible",  # following it is this drone's job (see SwarmWorld.known_anomalies)
    "staleness",  # age of the news over the anomaly memory
    "present",
)

#: Values of the ``base`` block, in order.
BASE_FEATURES = (
    "direction_x",
    "direction_y",
    "distance",  # 3D, over the map diagonal
    "in_range",  # close enough to talk to the base
    "pending",  # holds anomaly news the base has not acknowledged
)


@dataclass(frozen=True)
class ObservationSpec:
    """Shape parameters of the observation vector.

    Attributes:
        patch_size: side of each egocentric window, in pooled blocks.
        patch_stride: cells per pooled block. The window therefore spans
            ``patch_size * patch_stride`` cells, giving a wide field of view at
            a coarse resolution without inflating the vector.
        n_neighbor_slots: how many other drones are reported, nearest first.
        n_anomaly_slots: how many known anomalies are reported, nearest first.
            Only used when the world has anomalies.
    """

    patch_size: int = 7
    patch_stride: int = 2
    n_neighbor_slots: int = 4
    n_anomaly_slots: int = 2

    def __post_init__(self) -> None:
        if self.patch_size < 1 or self.patch_size % 2 == 0:
            raise ValueError("patch_size must be a positive odd number")
        if self.patch_stride < 1:
            raise ValueError("patch_stride must be >= 1")
        if self.n_neighbor_slots < 0 or self.n_anomaly_slots < 0:
            raise ValueError("n_neighbor_slots and n_anomaly_slots must be >= 0")

    @property
    def patch_cells(self) -> int:
        """Side of the window measured in grid cells."""
        return self.patch_size * self.patch_stride

    @property
    def patch_len(self) -> int:
        return self.patch_size * self.patch_size


class ObservationBuilder:
    """Builds the per-drone observation vector for a :class:`SwarmWorld`."""

    PATCHES = (
        "unexplored_patch",
        "own_territory_patch",
        "others_territory_patch",
        "idleness_patch",
        "skyline_patch",
    )

    def __init__(self, world: SwarmWorld, spec: ObservationSpec | None = None) -> None:
        self.world = world
        self.spec = spec or ObservationSpec()
        self.layout = self._build_layout()
        self.size = sum(length for _, length in self.layout.values())

        self._extent = world.map.extent
        self._extent = np.where(self._extent > 0.0, self._extent, 1.0)
        self._step_scale = world.config.step_scale
        self._pad = (self.spec.patch_cells // 2) + self.spec.patch_stride
        self._diagonal = float(np.linalg.norm(world.map.extent)) or 1.0

    def _build_layout(self) -> dict[str, tuple[int, int]]:
        """Map each block of the vector to ``(offset, length)``."""
        blocks = [("position", 3), ("velocity", 3), ("contact", 2), ("camera", 3)]
        blocks += [(name, self.spec.patch_len) for name in self.PATCHES]
        blocks.append(("neighbors", len(NEIGHBOR_FEATURES) * self.spec.n_neighbor_slots))
        if self.world.anomalies is not None:
            blocks.append(("anomalies", len(ANOMALY_FEATURES) * self.spec.n_anomaly_slots))
            blocks.append(("base", len(BASE_FEATURES)))

        layout: dict[str, tuple[int, int]] = {}
        offset = 0
        for name, length in blocks:
            layout[name] = (offset, length)
            offset += length
        return layout

    # --- Observation ------------------------------------------------------

    def build(self, drone_index: int) -> np.ndarray:
        """Observation vector for one drone, as ``float32`` in ``[-1, 1]``."""
        world = self.world
        position = world.positions[drone_index]
        mine, theirs = world.territory_fields(drone_index)
        patrollable = world.coverage.patrollable
        unexplored = patrollable & ~world.discovered_field(drone_index)

        parts = [
            self._position_block(position),
            self._velocity_block(world.velocities[drone_index]),
            np.array(
                [float(world.blocked[drone_index]), float(world.drone_blocked[drone_index])]
            ),
            self._camera_block(position),
            self._fraction_patch(unexplored, position),
            self._fraction_patch(mine, position),
            self._fraction_patch(theirs, position),
            self._idleness_patch(drone_index, position),
            self._skyline_patch(position),
            self._neighbor_block(drone_index, position),
        ]
        if world.anomalies is not None:
            parts.append(self._anomaly_block(drone_index, position))
            parts.append(self._base_block(drone_index, position))
        return np.concatenate(parts).astype(np.float32, copy=False)

    def build_all(self) -> np.ndarray:
        """Observations for the whole swarm, shape ``(n_drones, size)``."""
        return np.stack([self.build(i) for i in range(self.world.n_drones)], axis=0)

    # --- Blocks -----------------------------------------------------------

    def _position_block(self, position: np.ndarray) -> np.ndarray:
        """Position mapped from the flyable box to ``[-1, 1]``."""
        low = self.world.map.low
        return np.clip(2.0 * (position - low) / self._extent - 1.0, -1.0, 1.0)

    def _velocity_block(self, velocity: np.ndarray) -> np.ndarray:
        """Last realised displacement, in units of the maximum step."""
        return np.clip(velocity / self._step_scale, -1.0, 1.0)

    def _camera_block(self, position: np.ndarray) -> np.ndarray:
        """Camera state: sweep width, whether the altitude band is respected,
        and the signed distance to the best scanning altitude."""
        sensor = self.world.config.sensor
        altitude = float(position[2])
        radius = sensor.radius(altitude)
        best = sensor.best_radius if sensor.best_radius > 0 else 1.0
        ceiling = max(self.world.map.ceiling, 1e-9)
        return np.array(
            [
                radius / best,
                1.0 if radius > 0.0 else 0.0,
                np.clip((altitude - sensor.best_altitude) / ceiling, -1.0, 1.0),
            ],
            dtype=np.float64,
        )

    def _fraction_patch(self, mask: np.ndarray, position: np.ndarray) -> np.ndarray:
        """Share of each pooled block where ``mask`` holds; ``0`` off the map."""
        window = self._extract_window(mask.astype(np.float64), position, pad_value=0.0)
        return self._pool(window, np.mean)

    def _idleness_patch(self, drone_index: int, position: np.ndarray) -> np.ndarray:
        """How stale the surrounding ground is believed to be."""
        field = self.world.idleness_field(drone_index)
        window = self._extract_window(field, position, pad_value=0.0)
        return self._pool(window, np.mean)

    def _skyline_patch(self, position: np.ndarray) -> np.ndarray:
        """Local obstacle heights, relative to the drone.

        Values are normalised by the ceiling and offset by the drone's own
        altitude, so a positive entry means "that block is above me". Cells
        outside the map read ``1``, i.e. an infinitely tall wall.
        """
        ceiling = max(self.world.map.ceiling, 1e-9)
        heights = self.world.coverage.obstacle_height / ceiling
        window = self._extract_window(heights, position, pad_value=1.0)
        pooled = self._pool(window, np.max)
        altitude = float(position[2]) / ceiling
        return np.clip(pooled - altitude, -1.0, 1.0)

    def _neighbor_block(self, drone_index: int, position: np.ndarray) -> np.ndarray:
        """Other drones from the communication table, nearest first.

        Each entry gives the direction to where the drone was last heard to be,
        its distance at three scales (whole map, radio range, body contact) and
        how old the news is. Unused slots are all zeros.
        """
        width = len(NEIGHBOR_FEATURES)
        slots = self.spec.n_neighbor_slots
        block = np.zeros(width * slots, dtype=np.float64)
        if slots == 0:
            return block

        _, positions, ages = self.world.known_drones(drone_index)
        if ages.size == 0:
            return block

        config = self.world.config
        offsets = positions - position
        distances = np.linalg.norm(offsets, axis=1)
        order = np.argsort(distances, kind="stable")[:slots]

        body = 2.0 * config.drone_radius
        comm = max(config.comm_radius, 1e-9)
        for slot, k in enumerate(order):
            distance = float(distances[k])
            direction = offsets[k] / distance if distance > 1e-9 else np.zeros(3)
            contact = (
                np.clip(1.0 - (distance - body) / (2.0 * body), 0.0, 1.0) if body > 0 else 0.0
            )
            block[width * slot : width * (slot + 1)] = [
                *direction,
                min(distance / self._diagonal, 1.0),
                np.clip(1.0 - distance / comm, 0.0, 1.0),
                contact,
                min(float(ages[k]) / config.max_idleness, 1.0),
                1.0,
            ]
        return block

    def _anomaly_block(self, drone_index: int, position: np.ndarray) -> np.ndarray:
        """Known anomalies, nearest first. Unused slots are all zeros."""
        width = len(ANOMALY_FEATURES)
        slots = self.spec.n_anomaly_slots
        block = np.zeros(width * slots, dtype=np.float64)

        positions, ages, responsible = self.world.known_anomalies(drone_index)
        if slots == 0 or ages.size == 0:
            return block

        offsets = positions - position[:2]
        distances = np.linalg.norm(offsets, axis=1)
        order = np.argsort(distances, kind="stable")[:slots]
        camera = self.world.config.sensor.radius(float(position[2]))
        memory = self.world.anomalies.config.memory

        for slot, k in enumerate(order):
            distance = float(distances[k])
            direction = offsets[k] / distance if distance > 1e-9 else np.zeros(2)
            block[width * slot : width * (slot + 1)] = [
                *direction,
                min(distance / self._diagonal, 1.0),
                1.0 if camera > 0.0 and distance <= camera else 0.0,
                1.0 if responsible[k] else 0.0,
                min(float(ages[k]) / memory, 1.0),
                1.0,
            ]
        return block

    def _base_block(self, drone_index: int, position: np.ndarray) -> np.ndarray:
        """Where the base station is, and whether there is news to bring it."""
        tracker = self.world.anomalies
        offset = tracker.base_position - position
        planar = float(np.linalg.norm(offset[:2]))
        direction = offset[:2] / planar if planar > 1e-9 else np.zeros(2)
        distance = float(np.linalg.norm(offset))
        return np.array(
            [
                *direction,
                min(distance / self._diagonal, 1.0),
                1.0 if distance <= tracker.base_range else 0.0,
                1.0 if self.world.pending_report(drone_index) else 0.0,
            ],
            dtype=np.float64,
        )

    # --- Window helpers ---------------------------------------------------

    def _extract_window(
        self, field: np.ndarray, position: np.ndarray, pad_value: float
    ) -> np.ndarray:
        """Cut a ``patch_cells`` square out of ``field``, centred on the drone."""
        col, row = self.world.coverage.position_to_cell(position[0], position[1])
        pad = self._pad
        padded = np.pad(field, pad, mode="constant", constant_values=pad_value)

        half = self.spec.patch_cells // 2
        c0 = col + pad - half
        r0 = row + pad - half
        size = self.spec.patch_cells
        return padded[c0 : c0 + size, r0 : r0 + size]

    def _pool(self, window: np.ndarray, reducer) -> np.ndarray:
        """Reduce a ``patch_cells`` square into ``patch_size`` blocks."""
        stride = self.spec.patch_stride
        if stride == 1:
            return window.reshape(-1)
        side = self.spec.patch_size
        blocks = window.reshape(side, stride, side, stride)
        return reducer(blocks, axis=(1, 3)).reshape(-1)

    # --- Introspection ----------------------------------------------------

    def describe_layout(self) -> str:
        """Human-readable map of the observation vector, for docs and debugging."""
        lines = [f"observation size: {self.size}"]
        for name, (offset, length) in self.layout.items():
            lines.append(f"  [{offset:3d}:{offset + length:3d}] {name} ({length})")
        return "\n".join(lines)

    def slice_of(self, block: str) -> slice:
        """Slice covering a named block of the observation vector."""
        offset, length = self.layout[block]
        return slice(offset, offset + length)
