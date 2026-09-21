"""Geometry parity with the Elixir simulator, plus the new altitude rules."""

from __future__ import annotations

import math

import pytest

from swarm_env import geometry
from swarm_env.maps.base import INFINITE_HEIGHT, Structure

SQUARE = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]


def wall(height: float = INFINITE_HEIGHT) -> Structure:
    return Structure(id=1, points=tuple(SQUARE), height=height)


class TestPrimitives:
    def test_clamp_matches_elixir_doctests(self):
        assert geometry.clamp(15, 0, 10) == 10
        assert geometry.clamp(-3, 0, 10) == 0
        assert geometry.clamp(5, 0, 10) == 5

    def test_euclidean_distance_in_2d_and_3d(self):
        assert geometry.euclidean_distance((0, 0), (3, 4)) == pytest.approx(5.0)
        assert geometry.euclidean_distance((0, 0, 0), (1, 2, 2)) == pytest.approx(3.0)

    def test_horizontal_distance_ignores_altitude(self):
        assert geometry.horizontal_distance((0, 0, 500), (3, 4, 0)) == pytest.approx(5.0)


class TestPointInPolygon:
    def test_inside_and_outside(self):
        assert geometry.point_in_polygon((5.0, 5.0), SQUARE)
        assert not geometry.point_in_polygon((15.0, 5.0), SQUARE)
        assert not geometry.point_in_polygon((5.0, 15.0), SQUARE)

    def test_degenerate_polygon_is_never_entered(self):
        assert not geometry.point_in_polygon((0.0, 0.0), [(0.0, 0.0), (1.0, 1.0)])

    def test_concave_polygon(self):
        # An L shape: the notch at (8, 8) must read as outside.
        shape = [(0, 0), (10, 0), (10, 5), (5, 5), (5, 10), (0, 10)]
        assert geometry.point_in_polygon((2.0, 2.0), shape)
        assert geometry.point_in_polygon((2.0, 8.0), shape)
        assert not geometry.point_in_polygon((8.0, 8.0), shape)


class TestSegmentIntersection:
    def test_crossing_segments(self):
        assert geometry.segments_intersect((0, 0), (10, 10), (0, 10), (10, 0))

    def test_touching_segments_do_not_count(self):
        # Elixir uses a strict `d1 * d2 < 0` test, so shared endpoints are not
        # intersections. Keeping that avoids spurious collisions on wall corners.
        assert not geometry.segments_intersect((0, 0), (5, 5), (5, 5), (10, 0))

    def test_segment_crossing_polygon(self):
        assert geometry.segment_intersects_polygon((-5, 5), (15, 5), SQUARE)
        assert not geometry.segment_intersects_polygon((-5, 15), (15, 15), SQUARE)


class TestSegmentBelowHeight:
    def test_fully_below_keeps_whole_segment(self):
        clipped = geometry.segment_below_height((0, 0, 10), (10, 0, 20), 50.0)
        assert clipped == ((0, 0), (10, 0))

    def test_fully_above_returns_none(self):
        assert geometry.segment_below_height((0, 0, 60), (10, 0, 70), 50.0) is None

    def test_climbing_over_a_roof_keeps_only_the_lower_part(self):
        clipped = geometry.segment_below_height((0, 0, 0), (10, 0, 100), 50.0)
        assert clipped is not None
        low, high = clipped
        assert low == (0, 0)
        assert high[0] == pytest.approx(5.0)

    def test_descending_through_a_roof_keeps_the_lower_part(self):
        clipped = geometry.segment_below_height((0, 0, 100), (10, 0, 0), 50.0)
        assert clipped is not None
        low, high = clipped
        assert low[0] == pytest.approx(5.0)
        assert high == (10, 0)


class TestPathCollides:
    def test_no_structures_never_collides(self):
        assert not geometry.path_collides((0, 0, 0), (100, 100, 100), [])

    def test_infinite_wall_reproduces_the_2d_rule(self):
        structures = [wall()]
        # Landing inside.
        assert geometry.path_collides((-5, 5, 40), (5, 5, 40), structures)
        # Passing straight through at any altitude.
        assert geometry.path_collides((-5, 5, 900), (15, 5, 900), structures)
        # Passing beside it.
        assert not geometry.path_collides((-5, 15, 40), (15, 15, 40), structures)

    def test_finite_building_can_be_overflown(self):
        structures = [wall(height=50.0)]
        assert not geometry.path_collides((-5, 5, 60), (15, 5, 60), structures)
        assert geometry.path_collides((-5, 5, 40), (15, 5, 40), structures)

    def test_landing_inside_a_building_below_its_roof_is_blocked(self):
        structures = [wall(height=50.0)]
        assert geometry.path_collides((5, 5, 60), (5, 5, 40), structures)

    def test_hovering_above_a_roof_is_allowed(self):
        structures = [wall(height=50.0)]
        assert not geometry.path_collides((5, 5, 60), (5, 5, 55), structures)

    def test_diving_into_a_building_while_crossing_the_roof_is_blocked(self):
        structures = [wall(height=50.0)]
        # Starts above the roof outside the footprint, ends inside and below it.
        assert geometry.path_collides((-5, 5, 60), (5, 5, 10), structures)


class TestPolygonHelpers:
    def test_structure_height_at(self):
        structures = [wall(height=50.0)]
        assert geometry.structure_height_at((5.0, 5.0), structures) == 50.0
        assert geometry.structure_height_at((50.0, 50.0), structures) == 0.0

    def test_centroid_of_a_square(self):
        cx, cy = geometry.polygon_centroid(SQUARE)
        assert cx == pytest.approx(5.0)
        assert cy == pytest.approx(5.0)

    def test_bounds(self):
        assert geometry.polygon_bounds(SQUARE) == (0.0, 0.0, 10.0, 10.0)


class TestStepToward:
    def test_moves_one_step_along_the_direction(self):
        result = geometry.step_toward((0, 0, 0), (10, 0, 0), step_size=3.0)
        assert result.tolist() == pytest.approx([3.0, 0.0, 0.0])

    def test_snaps_to_target_when_within_one_step(self):
        result = geometry.step_toward((0, 0, 0), (1, 0, 0), step_size=3.0)
        assert result.tolist() == pytest.approx([1.0, 0.0, 0.0])

    def test_handles_a_zero_length_move(self):
        result = geometry.step_toward((4, 4, 4), (4, 4, 4), step_size=3.0)
        assert result.tolist() == pytest.approx([4.0, 4.0, 4.0])
        assert not math.isnan(result[0])


class TestSweptMinDistances:
    def test_a_head_on_swap_is_caught_mid_tick(self):
        import numpy as np

        start = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
        end = np.array([[10.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        # Both end points are 10 apart; halfway through they coincide.
        assert geometry.swept_min_distances(start, end)[0, 1] == pytest.approx(0.0)

    def test_parallel_moves_keep_their_distance(self):
        import numpy as np

        start = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
        end = start + [0.0, 5.0, 0.0]
        assert geometry.swept_min_distances(start, end)[0, 1] == pytest.approx(10.0)

    def test_diverging_moves_are_closest_at_the_start(self):
        import numpy as np

        start = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
        end = np.array([[-5.0, 0.0, 0.0], [15.0, 0.0, 0.0]])
        assert geometry.swept_min_distances(start, end)[0, 1] == pytest.approx(10.0)

    def test_matrix_is_symmetric_with_an_infinite_diagonal(self):
        import numpy as np

        rng = np.random.default_rng(0)
        start = rng.uniform(0, 100, size=(5, 3))
        end = start + rng.uniform(-5, 5, size=(5, 3))
        distances = geometry.swept_min_distances(start, end)
        assert np.allclose(distances, distances.T)
        assert np.all(np.isinf(np.diag(distances)))
