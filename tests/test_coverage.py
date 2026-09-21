"""The idleness grid and the altitude-dependent sensor model."""

from __future__ import annotations

import math

import numpy as np
import pytest

from swarm_env.coverage import CoverageGrid, SensorSpec
from swarm_env.maps import get_map


@pytest.fixture
def grid() -> CoverageGrid:
    return CoverageGrid(get_map("clean"), cell_size=20.0, max_idleness=100.0)


class TestSensorSpec:
    def test_radius_grows_with_altitude_inside_the_band(self):
        sensor = SensorSpec(fov_deg=90.0, min_scan_altitude=10.0, max_scan_altitude=120.0)
        assert sensor.radius(50.0) == pytest.approx(50.0)  # tan(45°) == 1
        assert sensor.radius(100.0) > sensor.radius(50.0)

    def test_radius_is_zero_outside_the_band(self):
        sensor = SensorSpec(min_scan_altitude=10.0, max_scan_altitude=120.0)
        assert sensor.radius(5.0) == 0.0
        assert sensor.radius(200.0) == 0.0

    def test_radius_is_capped(self):
        sensor = SensorSpec(max_scan_altitude=500.0, max_sensor_radius=80.0)
        assert sensor.radius(400.0) == pytest.approx(80.0)

    def test_best_altitude_is_the_one_that_maximises_the_footprint(self):
        wide = SensorSpec(max_scan_altitude=120.0, max_sensor_radius=1000.0)
        assert wide.best_altitude == pytest.approx(120.0)
        assert wide.radius(wide.best_altitude) == pytest.approx(wide.best_radius)

        capped = SensorSpec(fov_deg=90.0, max_scan_altitude=500.0, max_sensor_radius=80.0)
        assert capped.best_altitude == pytest.approx(80.0)


class TestGridShape:
    def test_dimensions_follow_the_elixir_cell_grid(self, grid):
        # Geometry.build_cell_grid/3 uses div(width, cell_size) + 1.
        assert grid.n_cols == 500 // 20 + 1
        assert grid.n_rows == 500 // 20 + 1

    def test_rejects_a_non_positive_cell_size(self):
        with pytest.raises(ValueError):
            CoverageGrid(get_map("clean"), cell_size=0.0)

    def test_position_to_cell_is_clamped_to_the_grid(self, grid):
        assert grid.position_to_cell(0.0, 0.0) == (0, 0)
        assert grid.position_to_cell(-50.0, -50.0) == (0, 0)
        assert grid.position_to_cell(10_000.0, 10_000.0) == (
            grid.n_cols - 1,
            grid.n_rows - 1,
        )

    def test_cells_inside_buildings_are_not_patrollable(self):
        city = CoverageGrid(get_map("city"), cell_size=10.0)
        block = get_map("city").structures[0]
        col, row = city.position_to_cell(*block.centroid)

        assert not city.patrollable[col, row]
        assert city.obstacle_height[col, row] == pytest.approx(block.height)
        assert city.n_patrollable < city.n_cols * city.n_rows


class TestIdleness:
    def test_ageing_raises_idleness_and_respects_the_cap(self, grid):
        for _ in range(150):
            grid.age()
        assert grid.mean_idleness() == pytest.approx(100.0)
        assert grid.max_idleness_now() == pytest.approx(100.0)

    def test_observing_resets_idleness_and_counts_a_visit(self, grid):
        for _ in range(10):
            grid.age()
        cols = np.array([1, 2])
        rows = np.array([1, 2])
        grid.observe(cols, rows)

        assert grid.idleness[1, 1] == 0.0
        assert grid.visit_count[1, 1] == 1
        assert grid.idleness[5, 5] == pytest.approx(10.0)

    def test_coverage_fraction_tracks_visited_cells(self, grid):
        assert grid.coverage_fraction() == 0.0
        cols, rows = np.nonzero(grid.patrollable)
        grid.observe(cols, rows)
        assert grid.coverage_fraction() == pytest.approx(1.0)

    def test_reset_clears_the_field(self, grid):
        for _ in range(5):
            grid.age()
        grid.observe(np.array([0]), np.array([0]))
        grid.reset()

        assert grid.mean_idleness() == 0.0
        assert grid.coverage_fraction() == 0.0


class TestVisibility:
    def test_footprint_grows_with_altitude(self, grid):
        sensor = SensorSpec(fov_deg=90.0, min_scan_altitude=10.0, max_scan_altitude=200.0)
        low = grid.visible_cells(np.array([250.0, 250.0, 30.0]), sensor)
        high = grid.visible_cells(np.array([250.0, 250.0, 120.0]), sensor)
        assert len(high[0]) > len(low[0])

    def test_nothing_is_seen_outside_the_altitude_band(self, grid):
        sensor = SensorSpec(min_scan_altitude=10.0, max_scan_altitude=120.0)
        cols, _ = grid.visible_cells(np.array([250.0, 250.0, 500.0]), sensor)
        assert cols.size == 0

    def test_cells_are_hidden_under_a_roof_above_the_drone(self):
        city = CoverageGrid(get_map("city"), cell_size=10.0)
        sensor = SensorSpec(fov_deg=90.0, min_scan_altitude=10.0, max_scan_altitude=300.0)
        block = get_map("city").structures[0]
        cx, cy = block.centroid

        cols, rows = city.visible_cells(np.array([cx, cy, 200.0]), sensor)
        seen = set(zip(cols.tolist(), rows.tolist()))
        assert city.position_to_cell(cx, cy) not in seen

    def test_visibility_is_clipped_to_the_map(self, grid):
        sensor = SensorSpec(fov_deg=90.0, min_scan_altitude=1.0, max_scan_altitude=300.0)
        cols, rows = grid.visible_cells(np.array([0.0, 0.0, 100.0]), sensor)
        assert cols.min() >= 0 and rows.min() >= 0
        assert cols.max() < grid.n_cols and rows.max() < grid.n_rows


class TestNormalisation:
    def test_cells_per_scan_matches_the_disc_area(self, grid):
        sensor = SensorSpec(fov_deg=90.0, max_scan_altitude=120.0, max_sensor_radius=1000.0)
        expected = math.pi * (120.0 / grid.cell_size) ** 2
        assert grid.cells_per_scan(sensor) == pytest.approx(expected)

    def test_normalized_idleness_stays_in_the_unit_range(self, grid):
        for _ in range(500):
            grid.age()
        field = grid.normalized_idleness
        assert field.min() >= 0.0
        assert field.max() <= 1.0


class TestSetMap:
    def test_obstacle_heights_follow_the_new_roofs(self):
        params = get_map("city")
        grid = CoverageGrid(params, cell_size=10.0)
        block = params.structures[0]
        col, row = grid.position_to_cell(*block.centroid)

        grid.set_map(params.with_heights([33.0] * len(params.structures)))
        assert grid.obstacle_height[col, row] == pytest.approx(33.0)
        assert not grid.patrollable[col, row]

    def test_rejects_a_map_of_another_size(self):
        grid = CoverageGrid(get_map("clean"))
        with pytest.raises(ValueError):
            grid.set_map(get_map("big_clean"))
