"""The ported maps must match the Elixir footprints and stay flyable."""

from __future__ import annotations

import math

import numpy as np
import pytest

from swarm_env.maps import available_maps, get_map
from swarm_env.maps.base import MapParams, Structure

# Footprints copied from lib/simulator/maps/impl/*.ex — if one of these ever
# fails, the Python port has drifted from the simulator.
ELIXIR_FOOTPRINTS = {
    "clean": (500, 500, (250, 250), 0),
    "big_clean": (1000, 500, (500, 250), 0),
    "city": (500, 500, (250, 250), 8),
    "square_obstacle": (1000, 500, (200, 250), 1),
    "maze_corridors": (1200, 600, (60, 300), 18),
    "indoor_rooms": (1200, 600, (60, 300), 52),
    "scattered_islands": (1200, 600, (60, 300), 12),
}


@pytest.mark.parametrize("name", sorted(ELIXIR_FOOTPRINTS))
class TestFootprintParity:
    def test_dimensions_and_structure_count(self, name):
        params = get_map(name)
        width, height, spawn_xy, n_structures = ELIXIR_FOOTPRINTS[name]

        assert (params.width, params.height) == (width, height)
        assert params.spawn_point[:2] == pytest.approx(spawn_xy)
        assert len(params.structures) == n_structures

    def test_spawn_point_is_open(self, name):
        params = get_map(name)
        assert not params.is_blocked(params.spawn_point)

    def test_spawn_altitude_is_inside_the_flyable_box(self, name):
        params = get_map(name)
        assert params.min_altitude <= params.spawn_point[2] <= params.ceiling


class TestAltitudePort:
    def test_indoor_walls_block_every_altitude(self):
        params = get_map("indoor_rooms")
        assert all(math.isinf(s.height) for s in params.structures)
        assert not params.has_finite_structures

    def test_outdoor_buildings_can_be_overflown(self):
        for name in ("city", "square_obstacle", "maze_corridors", "scattered_islands"):
            params = get_map(name)
            assert params.has_finite_structures, name
            assert all(s.height < params.ceiling for s in params.structures), name

    def test_city_block_can_be_crossed_above_its_roof(self):
        params = get_map("city")
        block = params.structures[0]
        cx, cy = block.centroid
        above = (cx, cy, block.height + 5.0)
        below = (cx, cy, block.height - 5.0)

        assert not params.is_blocked(above)
        assert params.is_blocked(below)

    def test_scattered_islands_have_distinct_heights(self):
        params = get_map("scattered_islands")
        heights = {s.height for s in params.structures}
        assert len(heights) > 1


class TestRegistry:
    def test_all_registered_maps_build(self):
        for name in available_maps():
            assert isinstance(get_map(name), MapParams)

    def test_unknown_map_falls_back_to_clean_with_a_warning(self):
        with pytest.warns(RuntimeWarning):
            params = get_map("does_not_exist")
        assert params.name == "clean"

    def test_passing_a_map_instance_returns_it_unchanged(self):
        params = get_map("city")
        assert get_map(params) is params


class TestMapParams:
    def test_clamp_position_keeps_drones_inside_the_box(self):
        params = get_map("clean")
        clamped = params.clamp_position([-50.0, 10_000.0, -3.0])
        assert clamped.tolist() == pytest.approx([0.0, params.height, params.min_altitude])

    def test_random_open_point_avoids_structures(self):
        params = get_map("city")
        rng = np.random.default_rng(0)
        for _ in range(50):
            point = params.random_open_point(rng, altitude=10.0)
            assert not params.is_blocked(point)

    def test_random_open_point_falls_back_when_everything_is_blocked(self):
        params = get_map("clean")
        blocked = MapParams(
            name="blocked",
            width=10,
            height=10,
            ceiling=10,
            spawn_point=(5.0, 5.0, 5.0),
            structures=(
                Structure(
                    id=1, points=((-1, -1), (11, -1), (11, 11), (-1, 11)), height=math.inf
                ),
            ),
        )
        rng = np.random.default_rng(0)
        fallback = (1.0, 2.0, 3.0)
        point = blocked.random_open_point(rng, fallback=fallback, max_attempts=5)
        assert point.tolist() == pytest.approx(list(fallback))
        assert params.name == "clean"

    def test_ground_obstacle_height_reports_the_tallest_roof(self):
        params = get_map("city")
        block = params.structures[0]
        cx, cy = block.centroid
        assert params.ground_obstacle_height(cx, cy) == pytest.approx(block.height)
        assert params.ground_obstacle_height(250.0, 250.0) == 0.0


class TestWithHeights:
    def test_returns_a_copy_with_new_roofs(self):
        params = get_map("city")
        heights = [float(10 * (i + 1)) for i in range(len(params.structures))]
        tall = params.with_heights(heights)

        assert [s.height for s in tall.structures] == heights
        assert [s.points for s in tall.structures] == [s.points for s in params.structures]
        assert params.structures[0].height != tall.structures[0].height  # original untouched

    def test_needs_one_height_per_structure(self):
        with pytest.raises(ValueError):
            get_map("city").with_heights([10.0])
