"""Ground grid, idleness and the camera model.

The map is split into square cells, like the ``@cell_size`` grid of the Elixir
``HeatmapWalk``. Each cell's *idleness* counts the ticks since a drone last saw
it: +1 per tick, back to 0 when seen.

Each drone has a downward camera. From altitude ``z`` it sees a disc of radius
``z * tan(fov / 2)``, but only inside the band ``[min_scan_altitude,
max_scan_altitude]``, so flying higher helps only up to a point. The camera also
can't see cells under a roof that is at or above the drone.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from swarm_env.geometry import point_in_polygon
from swarm_env.maps.base import MapParams


@dataclass(frozen=True)
class SensorSpec:
    """Downward camera, the same for every drone.

    Attributes:
        fov_deg: full field of view, in degrees.
        min_scan_altitude, max_scan_altitude: altitude band where the image is
            usable. Outside it the drone sees nothing.
        max_sensor_radius: cap on the ground radius.
    """

    fov_deg: float = 90.0
    min_scan_altitude: float = 10.0
    max_scan_altitude: float = 120.0
    max_sensor_radius: float = 150.0

    @property
    def tan_half_fov(self) -> float:
        return math.tan(math.radians(self.fov_deg) / 2.0)

    def radius(self, altitude: float) -> float:
        """Ground radius seen from ``altitude``; 0 outside the band."""
        if altitude < self.min_scan_altitude or altitude > self.max_scan_altitude:
            return 0.0
        return min(altitude * self.tan_half_fov, self.max_sensor_radius)

    @property
    def best_radius(self) -> float:
        """Largest ground radius the camera can reach."""
        return min(self.max_scan_altitude * self.tan_half_fov, self.max_sensor_radius)

    @property
    def best_altitude(self) -> float:
        """Altitude at which :attr:`best_radius` is reached."""
        if self.max_sensor_radius < self.max_scan_altitude * self.tan_half_fov:
            return self.max_sensor_radius / self.tan_half_fov
        return self.max_scan_altitude


class CoverageGrid:
    """Idleness of every ground cell of a map.

    Indexed ``(col, row)`` like in Elixir: ``col`` follows x, ``row`` follows y,
    so arrays are ``(n_cols, n_rows)`` (transpose them to draw as an image).
    """

    def __init__(
        self,
        map_params: MapParams,
        cell_size: float = 20.0,
        max_idleness: float = 200.0,
    ) -> None:
        if cell_size <= 0:
            raise ValueError("cell_size must be positive")

        self.map = map_params
        self.cell_size = float(cell_size)
        self.max_idleness = float(max_idleness)

        # ``+ 1`` matches Geometry.build_cell_grid/3 in the Elixir simulator.
        self.n_cols = int(map_params.width // self.cell_size) + 1
        self.n_rows = int(map_params.height // self.cell_size) + 1

        cols = (np.arange(self.n_cols, dtype=np.float64) + 0.5) * self.cell_size
        rows = (np.arange(self.n_rows, dtype=np.float64) + 0.5) * self.cell_size
        self.centers_x = np.minimum(cols, map_params.width)
        self.centers_y = np.minimum(rows, map_params.height)

        self.idleness = np.zeros((self.n_cols, self.n_rows), dtype=np.float64)
        self.visit_count = np.zeros((self.n_cols, self.n_rows), dtype=np.int64)
        self.set_map(map_params)
        self.reset()

    # --- Setup ------------------------------------------------------------

    def set_map(self, map_params: MapParams) -> None:
        """Switch to a map with the same size (e.g. new roof heights)."""
        if (map_params.width, map_params.height) != (self.map.width, self.map.height):
            raise ValueError("set_map needs a map with the same width and height")

        self.map = map_params
        self.obstacle_height = self._rasterize_obstacle_heights()
        # Cells under a building have nothing to patrol.
        self.patrollable = self.obstacle_height <= 0.0
        self.n_patrollable = int(self.patrollable.sum())
        self.idleness[~self.patrollable] = 0.0

    def _rasterize_obstacle_heights(self) -> np.ndarray:
        """Tallest structure roof over each cell centre."""
        heights = np.zeros((self.n_cols, self.n_rows), dtype=np.float64)
        if not self.map.structures:
            return heights

        for structure in self.map.structures:
            min_x, min_y, max_x, max_y = structure.bounds
            col_lo = max(0, int(min_x // self.cell_size) - 1)
            col_hi = min(self.n_cols - 1, int(max_x // self.cell_size) + 1)
            row_lo = max(0, int(min_y // self.cell_size) - 1)
            row_hi = min(self.n_rows - 1, int(max_y // self.cell_size) + 1)

            for col in range(col_lo, col_hi + 1):
                cx = self.centers_x[col]
                for row in range(row_lo, row_hi + 1):
                    cy = self.centers_y[row]
                    if point_in_polygon((cx, cy), structure.points):
                        heights[col, row] = max(
                            heights[col, row], min(structure.height, self.map.ceiling)
                        )
        return heights

    def reset(self) -> None:
        """Everything fresh, nothing visited."""
        self.idleness.fill(0.0)
        self.idleness[~self.patrollable] = 0.0
        self.visit_count.fill(0)

    # --- Simulation -------------------------------------------------------

    def age(self) -> None:
        """Advance idleness by one tick on every patrollable cell."""
        self.idleness[self.patrollable] += 1.0
        np.clip(self.idleness, 0.0, self.max_idleness, out=self.idleness)

    def position_to_cell(self, x: float, y: float) -> tuple[int, int]:
        """Grid cell containing ``(x, y)`` (``Geometry.position_to_cell/2``)."""
        col = int(min(max(int(x // self.cell_size), 0), self.n_cols - 1))
        row = int(min(max(int(y // self.cell_size), 0), self.n_rows - 1))
        return col, row

    def visible_cells(self, position: np.ndarray, sensor: SensorSpec) -> tuple[np.ndarray, np.ndarray]:
        """``(cols, rows)`` of the cells a camera at ``position`` sees.

        A cell is seen if it is patrollable, inside the camera disc, and not
        under a roof at or above the drone.
        """
        x, y, z = float(position[0]), float(position[1]), float(position[2])
        radius = sensor.radius(z)
        if radius <= 0.0:
            empty = np.empty(0, dtype=np.int64)
            return empty, empty

        col_lo = max(0, int((x - radius) // self.cell_size))
        col_hi = min(self.n_cols - 1, int((x + radius) // self.cell_size))
        row_lo = max(0, int((y - radius) // self.cell_size))
        row_hi = min(self.n_rows - 1, int((y + radius) // self.cell_size))
        if col_lo > col_hi or row_lo > row_hi:
            empty = np.empty(0, dtype=np.int64)
            return empty, empty

        sub_x = self.centers_x[col_lo : col_hi + 1, None]
        sub_y = self.centers_y[None, row_lo : row_hi + 1]
        within = (sub_x - x) ** 2 + (sub_y - y) ** 2 <= radius * radius

        window = (slice(col_lo, col_hi + 1), slice(row_lo, row_hi + 1))
        visible = within & self.patrollable[window] & (self.obstacle_height[window] < z)

        local_cols, local_rows = np.nonzero(visible)
        return local_cols + col_lo, local_rows + row_lo

    def observe(self, cols: np.ndarray, rows: np.ndarray) -> None:
        """Mark cells as just observed."""
        if cols.size == 0:
            return
        self.idleness[cols, rows] = 0.0
        self.visit_count[cols, rows] += 1

    # --- Metrics ----------------------------------------------------------

    @property
    def normalized_idleness(self) -> np.ndarray:
        """Idleness scaled to [0, 1]."""
        return self.idleness / self.max_idleness

    def mean_idleness(self) -> float:
        """Average idleness over patrollable cells, in ticks."""
        if self.n_patrollable == 0:
            return 0.0
        return float(self.idleness[self.patrollable].mean())

    def max_idleness_now(self) -> float:
        """Highest idleness over patrollable cells, in ticks."""
        if self.n_patrollable == 0:
            return 0.0
        return float(self.idleness[self.patrollable].max())

    def coverage_fraction(self) -> float:
        """Share of patrollable cells seen at least once this episode."""
        if self.n_patrollable == 0:
            return 1.0
        seen = (self.visit_count > 0) & self.patrollable
        return float(seen.sum()) / float(self.n_patrollable)

    def best_radius_in_cells(self, sensor: SensorSpec) -> float:
        """Widest sweep radius, measured in cells."""
        return sensor.best_radius / self.cell_size

    def cells_per_scan(self, sensor: SensorSpec) -> float:
        """Cells inside a full camera disc; used to scale the camera rewards."""
        return max(1.0, math.pi * (self.best_radius_in_cells(sensor) ** 2))
