"""Local observations for a single drone.

The Elixir simulator is strict about this: *"an algorithm must never reach
outside this state for information — the drone only knows what it has locally
and what the environment tells it"*. The observation built here respects that
rule. A drone sees:

* its own position, velocity and camera state;
* an egocentric window of the idleness field **as it believes it to be** —
  its own sweeps plus whatever neighbours have shared;
* an egocentric window of obstacle heights, i.e. the local skyline;
* the relative positions of the nearest neighbours inside the detection radius.

Everything is packed into one flat, normalised ``float32`` vector so the policy
stays a plain MLP that exports to ONNX in one piece for Ortex.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from swarm_env.world import SwarmWorld


@dataclass(frozen=True)
class ObservationSpec:
    """Shape parameters of the observation vector.

    Attributes:
        patch_size: side of the egocentric window, in pooled blocks.
        patch_stride: cells per pooled block. The window therefore spans
            ``patch_size * patch_stride`` cells, giving a wide field of view at
            a coarse resolution without inflating the vector.
        n_neighbor_slots: how many neighbours are reported, nearest first.
    """

    patch_size: int = 7
    patch_stride: int = 2
    n_neighbor_slots: int = 4

    def __post_init__(self) -> None:
        if self.patch_size < 1 or self.patch_size % 2 == 0:
            raise ValueError("patch_size must be a positive odd number")
        if self.patch_stride < 1:
            raise ValueError("patch_stride must be >= 1")
        if self.n_neighbor_slots < 0:
            raise ValueError("n_neighbor_slots must be >= 0")

    @property
    def patch_cells(self) -> int:
        """Side of the window measured in grid cells."""
        return self.patch_size * self.patch_stride

    @property
    def patch_len(self) -> int:
        return self.patch_size * self.patch_size


class ObservationBuilder:
    """Builds the per-drone observation vector for a :class:`SwarmWorld`."""

    def __init__(self, world: SwarmWorld, spec: ObservationSpec | None = None) -> None:
        self.world = world
        self.spec = spec or ObservationSpec()
        self.layout = self._build_layout()
        self.size = sum(length for _, length in self.layout.values())

        self._extent = world.map.extent
        self._extent = np.where(self._extent > 0.0, self._extent, 1.0)
        self._step_scale = world.config.step_scale
        self._pad = (self.spec.patch_cells // 2) + self.spec.patch_stride

    def _build_layout(self) -> dict[str, tuple[int, int]]:
        """Map each block of the vector to ``(offset, length)``."""
        blocks = [
            ("position", 3),
            ("velocity", 3),
            ("camera", 3),
            ("idleness_patch", self.spec.patch_len),
            ("skyline_patch", self.spec.patch_len),
            ("neighbors", 4 * self.spec.n_neighbor_slots),
        ]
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

        parts = [
            self._position_block(position),
            self._velocity_block(world.velocities[drone_index]),
            self._camera_block(position),
            self._idleness_patch(drone_index, position),
            self._skyline_patch(position),
            self._neighbor_block(drone_index, position),
        ]
        return np.concatenate(parts).astype(np.float32, copy=False)

    def build_all(self) -> np.ndarray:
        """Observations for the whole swarm, shape ``(n_drones, size)``."""
        return np.stack(
            [self.build(i) for i in range(self.world.n_drones)], axis=0
        )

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

    def _idleness_patch(self, drone_index: int, position: np.ndarray) -> np.ndarray:
        """Egocentric view of how stale the surrounding ground is.

        Cells outside the map read ``0``: there is nothing to patrol there, so
        the policy gets no reason to drift off the map.
        """
        field = self.world.idleness_field(drone_index)
        window = self._extract_window(field, position, pad_value=0.0)
        return self._pool(window, np.mean)

    def _skyline_patch(self, position: np.ndarray) -> np.ndarray:
        """Egocentric view of the local obstacle heights, relative to the drone.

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
        """Nearest neighbours as relative offsets plus a presence flag.

        Slots are filled nearest-first and zero-padded, so the block has a fixed
        width whatever the swarm size.
        """
        slots = self.spec.n_neighbor_slots
        block = np.zeros(4 * slots, dtype=np.float64)
        if slots == 0:
            return block

        neighbor_ids = self.world.neighbors[drone_index]
        if neighbor_ids.size == 0:
            return block

        radius = max(self.world.config.detection_radius, 1e-9)
        offsets = self.world.positions[neighbor_ids] - position
        distances = np.linalg.norm(offsets, axis=1)
        order = np.argsort(distances)[:slots]

        for slot, idx in enumerate(order):
            base = 4 * slot
            block[base : base + 3] = np.clip(offsets[idx] / radius, -1.0, 1.0)
            block[base + 3] = 1.0
        return block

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
