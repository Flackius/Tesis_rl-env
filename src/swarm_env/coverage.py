"""Ground coverage and idleness bookkeeping for the patrol task.

The map is discretised into square ground cells — the same idea as the
``@cell_size`` grid used by ``Simulator.Algorithms.HeatmapWalk``, which is the
Elixir simulator's own coverage-seeking algorithm and therefore the natural
baseline for this task.

Each cell carries an **idleness**: how many ticks have passed since a drone last
observed it. Idleness grows by one every tick and drops to zero when observed,
so a good patrol keeps the whole idleness field low.

Sensing is what makes altitude matter. Every drone carries a downward-facing
camera with a fixed field of view, so the ground disc it sees has radius

    r(z) = z * tan(fov / 2)

which grows with altitude — but the image only resolves usable detail while the
drone stays inside the altitude band ``[min_scan_altitude, max_scan_altitude]``.
Climbing therefore widens the sweep up to a point, and climbing over a building
to avoid it costs coverage while the drone is above the band. A cell is also
skipped when the drone flies below the roof of a structure standing over it,
since the camera cannot see through a roof.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from swarm_env.geometry import point_in_polygon
from swarm_env.maps.base import MapParams


@dataclass(frozen=True)
class SensorSpec:
    """Downward camera model shared by every drone.

    Attributes:
        fov_deg: full field of view of the camera, in degrees.
        min_scan_altitude: below this altitude the footprint is too small and
            motion blur too strong for the sweep to count.
        max_scan_altitude: above this altitude the ground sampling distance is
            too coarse for the sweep to count.
        max_sensor_radius: hard cap on the ground radius, in map units.
    """

    fov_deg: float = 90.0
    min_scan_altitude: float = 10.0
    max_scan_altitude: float = 120.0
    max_sensor_radius: float = 150.0

    @property
    def tan_half_fov(self) -> float:
        return math.tan(math.radians(self.fov_deg) / 2.0)

    def radius(self, altitude: float) -> float:
        """Ground radius seen from ``altitude`` (``0`` outside the usable band)."""
        if altitude < self.min_scan_altitude or altitude > self.max_scan_altitude:
            return 0.0
        return min(altitude * self.tan_half_fov, self.max_sensor_radius)

    @property
    def best_radius(self) -> float:
        """Largest ground radius the sensor can ever achieve."""
        return min(self.max_scan_altitude * self.tan_half_fov, self.max_sensor_radius)

    @property
    def best_altitude(self) -> float:
        """Altitude that achieves :attr:`best_radius` (the optimum to learn)."""
        if self.max_sensor_radius < self.max_scan_altitude * self.tan_half_fov:
            return self.max_sensor_radius / self.tan_half_fov
        return self.max_scan_altitude


class CoverageGrid:
    """Idleness field over the patrollable ground cells of a map.

    Grid indices follow the Elixir convention ``(col, row)``: ``col`` walks along
    ``x`` and ``row`` along ``y``, so every array here has shape
    ``(n_cols, n_rows)``. Use ``.T`` when rendering with an image convention.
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
        """Rebind to a map with the same footprint but, e.g., new roof heights."""
        if (map_params.width, map_params.height) != (self.map.width, self.map.height):
            raise ValueError("set_map needs a map with the same width and height")

        self.map = map_params
        self.obstacle_height = self._rasterize_obstacle_heights()
        # A cell whose ground is inside a building holds nothing to patrol.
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
        """Start a fresh patrol: nothing is stale and nothing has been visited."""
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
        """Cells observed from ``position``, as ``(cols, rows)`` index arrays.

        A cell is observed when it is patrollable, lies inside the ground disc
        seen from the drone's altitude, and is not covered by a roof standing at
        or above that altitude.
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
        """Idleness scaled to ``[0, 1]``; non-patrollable cells read ``0``."""
        return self.idleness / self.max_idleness

    def mean_idleness(self) -> float:
        """Average idleness over patrollable cells, in ticks."""
        if self.n_patrollable == 0:
            return 0.0
        return float(self.idleness[self.patrollable].mean())

    def max_idleness_now(self) -> float:
        """Worst idleness over patrollable cells, in ticks."""
        if self.n_patrollable == 0:
            return 0.0
        return float(self.idleness[self.patrollable].max())

    def coverage_fraction(self) -> float:
        """Fraction of patrollable cells observed at least once this episode."""
        if self.n_patrollable == 0:
            return 1.0
        seen = (self.visit_count > 0) & self.patrollable
        return float(seen.sum()) / float(self.n_patrollable)

    def best_radius_in_cells(self, sensor: SensorSpec) -> float:
        """Widest sweep radius, measured in cells."""
        return sensor.best_radius / self.cell_size

    def cells_per_scan(self, sensor: SensorSpec) -> float:
        """Cells in a full-radius sweep — used to normalise the coverage reward."""
        return max(1.0, math.pi * (self.best_radius_in_cells(sensor) ** 2))
