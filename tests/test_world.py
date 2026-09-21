"""Movement, collisions, communication, territory and reward rules of the world."""

from __future__ import annotations

import math
from dataclasses import fields

import numpy as np
import pytest

from swarm_env.baselines import get_baseline
from swarm_env.coverage import SensorSpec
from swarm_env.maps.base import MapParams, Structure
from swarm_env.world import REWARD_TERMS, RewardWeights, SwarmConfig, SwarmWorld

NO_REWARD = {f.name: 0.0 for f in fields(RewardWeights)}


def only(**weights: float) -> RewardWeights:
    """Reward weights with every term off except the ones given."""
    return RewardWeights(**{**NO_REWARD, **weights})


def hover(n_drones: int) -> np.ndarray:
    return np.zeros((n_drones, 3), dtype=np.float64)


def wall_map(height: float) -> MapParams:
    """A 100x100 map with one wall at x in [20, 30] spanning the whole map."""
    return MapParams(
        name="wall",
        width=100,
        height=100,
        ceiling=100,
        spawn_point=(10.0, 50.0, 30.0),
        structures=(
            Structure(id=1, points=((20, 0), (30, 0), (30, 100), (20, 100)), height=height),
        ),
    )


def pairwise_min_distance(positions: np.ndarray) -> float:
    diff = positions[:, None, :] - positions[None, :, :]
    distances = np.linalg.norm(diff, axis=-1)
    np.fill_diagonal(distances, np.inf)
    return float(distances.min())


class TestReset:
    def test_swarm_starts_in_a_tight_non_overlapping_formation(self):
        world = SwarmWorld(SwarmConfig(map="city", n_drones=8))
        world.reset(seed=0)
        spawn = np.asarray(world.map.spawn_point)

        assert np.allclose(world.positions[0], spawn)
        assert pairwise_min_distance(world.positions) >= 2 * world.config.drone_radius
        spread = np.linalg.norm(world.positions - spawn, axis=1).max()
        assert spread <= 3 * world.config.formation_spacing
        for position in world.positions:
            assert not world.map.is_blocked(position)

    def test_point_drones_can_still_spawn_together_like_elixir(self):
        world = SwarmWorld(SwarmConfig(map="clean", n_drones=3, drone_radius=0, spawn_spacing=0))
        assert np.allclose(world.positions, np.asarray(world.map.spawn_point))

    def test_spacing_tighter_than_the_bodies_is_rejected(self):
        with pytest.raises(ValueError, match="spawn_spacing"):
            SwarmConfig(n_drones=2, drone_radius=5.0, spawn_spacing=6.0)

    def test_spawn_jitter_keeps_drones_apart_and_outside_buildings(self):
        world = SwarmWorld(SwarmConfig(map="city", n_drones=8, spawn_jitter=20.0))
        world.reset(seed=1)
        assert pairwise_min_distance(world.positions) >= 2 * world.config.drone_radius
        for position in world.positions:
            assert not world.map.is_blocked(position)

    def test_reset_clears_the_episode(self):
        world = SwarmWorld(SwarmConfig(map="clean", n_drones=3, max_ticks=50))
        for _ in range(10):
            world.step(np.ones((3, 3)))
        world.reset(seed=0)

        assert world.tick_count == 0
        assert world.coverage.mean_idleness() == 0.0
        assert world.coverage.coverage_fraction() > 0.0  # the sweep before tick 1
        # The formation is inside radio range, so everyone has heard of everyone.
        assert np.all(world.known_age == 0.0)

    def test_seeding_makes_an_episode_reproducible(self):
        config = SwarmConfig(map="city", n_drones=4, spawn_jitter=15.0, max_ticks=30)
        actions = np.random.default_rng(7).uniform(-1, 1, size=(30, 4, 3))

        runs = []
        for _ in range(2):
            world = SwarmWorld(config)
            world.reset(seed=123)
            heights = [s.height for s in world.map.structures]
            for action in actions:
                world.step(action)
            runs.append((heights, world.positions.copy()))

        assert runs[0][0] == runs[1][0]
        assert np.array_equal(runs[0][1], runs[1][1])


class TestRandomHeights:
    def test_roofs_are_drawn_inside_the_configured_range(self):
        world = SwarmWorld(SwarmConfig(map="city", building_height_range=(40.0, 90.0)))
        world.reset(seed=0)
        heights = [s.height for s in world.map.structures]

        assert all(40.0 <= h <= 90.0 for h in heights)
        assert len(set(heights)) > 1

    def test_each_reset_draws_a_new_skyline(self):
        world = SwarmWorld(SwarmConfig(map="city"))

        def skyline(seed: int) -> list[float]:
            world.reset(seed=seed)
            return [s.height for s in world.map.structures]

        assert skyline(0) != skyline(1)
        assert skyline(0) == skyline(0)

    def test_infinite_walls_stay_infinite(self):
        world = SwarmWorld(SwarmConfig(map="indoor_rooms"))
        world.reset(seed=0)
        assert all(math.isinf(s.height) for s in world.map.structures)

    def test_can_be_switched_off(self):
        world = SwarmWorld(SwarmConfig(map="city", random_building_heights=False))
        world.reset(seed=0)
        assert world.map is world.base_map

    def test_coverage_grid_follows_the_new_roofs(self):
        world = SwarmWorld(SwarmConfig(map="city"))
        world.reset(seed=3)
        block = world.map.structures[0]
        col, row = world.coverage.position_to_cell(*block.centroid)
        assert world.coverage.obstacle_height[col, row] == pytest.approx(block.height)

    def test_collisions_use_this_episodes_roofs(self):
        def crosses_the_wall(height_range: tuple[float, float]) -> bool:
            config = SwarmConfig(
                map=wall_map(height=50.0), n_drones=1, max_step=20.0,
                building_height_range=height_range,
            )
            world = SwarmWorld(config)
            world.reset(seed=0)
            world.positions[0] = [10.0, 50.0, 30.0]
            world.step(np.array([[1.0, 0.0, 0.0]]))
            return not bool(world.blocked[0])

        assert crosses_the_wall((10.0, 20.0))  # roof below the drone
        assert not crosses_the_wall((60.0, 70.0))  # roof above it


class TestMovement:
    def test_action_is_scaled_by_the_step_size(self):
        world = SwarmWorld(SwarmConfig(map="clean", n_drones=1))
        before = world.positions[0].copy()
        world.step(np.array([[1.0, 0.0, 0.0]]))
        assert (world.positions[0] - before)[0] == pytest.approx(world.config.max_step)

    def test_actions_are_clipped_to_the_unit_cube(self):
        world = SwarmWorld(SwarmConfig(map="clean", n_drones=1))
        before = world.positions[0].copy()
        world.step(np.array([[50.0, 0.0, 0.0]]))
        assert (world.positions[0] - before)[0] == pytest.approx(world.config.max_step)

    def test_drones_stay_inside_the_flyable_box(self):
        world = SwarmWorld(SwarmConfig(map="clean", n_drones=2, max_ticks=500))
        rng = np.random.default_rng(0)
        for _ in range(300):
            world.step(rng.uniform(-1.0, 1.0, size=(2, 3)))
        assert np.all(world.positions >= world.map.low - 1e-9)
        assert np.all(world.positions <= world.map.high + 1e-9)

    def test_a_blocked_move_leaves_the_drone_in_place(self):
        config = SwarmConfig(
            map=wall_map(height=math.inf), n_drones=1, max_step=20.0,
            random_building_heights=False,
        )
        world = SwarmWorld(config)
        before = world.positions[0].copy()
        world.step(np.array([[1.0, 0.0, 0.0]]))

        assert np.allclose(world.positions[0], before)
        assert bool(world.blocked[0])

    def test_a_finite_building_can_be_overflown(self):
        config = SwarmConfig(
            map=wall_map(height=20.0), n_drones=1, max_step=20.0,
            random_building_heights=False,
        )
        world = SwarmWorld(config)
        world.step(np.array([[1.0, 0.0, 0.0]]))

        assert world.positions[0][0] == pytest.approx(30.0)
        assert not bool(world.blocked[0])


class TestDroneCollisions:
    @staticmethod
    def pair(radius: float = 5.0, **overrides) -> SwarmWorld:
        config = SwarmConfig(map="clean", n_drones=2, drone_radius=radius, **overrides)
        world = SwarmWorld(config)
        world.reset(seed=0)
        return world

    def test_head_on_moves_are_both_stopped(self):
        world = self.pair()
        world.positions[:] = [[100.0, 100.0, 50.0], [112.0, 100.0, 50.0]]
        before = world.positions.copy()

        world.step(np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]))

        assert np.allclose(world.positions, before)
        assert world.drone_blocked.tolist() == [True, True]
        assert not world.blocked.any()

    def test_paths_that_cross_mid_tick_are_caught(self):
        # The end points are 5 apart, clear of two radii (2); the paths are not.
        world = self.pair(radius=1.0)
        world.positions[:] = [[100.0, 100.0, 50.0], [105.0, 100.0, 50.0]]

        world.step(np.array([[1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]]))

        assert world.drone_blocked.all()

    def test_only_the_drone_that_moves_into_another_is_stopped(self):
        world = self.pair()
        world.positions[:] = [[100.0, 100.0, 50.0], [111.0, 100.0, 50.0]]

        world.step(np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]))

        assert world.drone_blocked.tolist() == [True, False]

    def test_moving_away_from_a_neighbour_is_allowed(self):
        world = self.pair()
        world.positions[:] = [[100.0, 100.0, 50.0], [111.0, 100.0, 50.0]]

        world.step(np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]))

        assert not world.drone_blocked.any()
        assert world.positions[0, 0] == pytest.approx(95.0)

    def test_bodies_never_overlap_in_a_crowd(self):
        world = SwarmWorld(SwarmConfig(map="clean", n_drones=8, max_ticks=500))
        world.reset(seed=0)
        rng = np.random.default_rng(0)
        clearance = 2 * world.config.drone_radius

        for _ in range(300):
            world.step(rng.uniform(-1.0, 1.0, size=(8, 3)))
            assert pairwise_min_distance(world.positions) >= clearance - 1e-6

    def test_a_stopped_move_is_penalised(self):
        world = self.pair(rewards=only(drone_collision=1.0))
        world.positions[:] = [[100.0, 100.0, 50.0], [112.0, 100.0, 50.0]]

        rewards, metrics = world.step(np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]))

        assert rewards.tolist() == pytest.approx([-1.0, -1.0])
        assert metrics["drone_collisions"] == 2

    def test_point_drones_pass_through_each_other(self):
        world = self.pair(radius=0.0, spawn_spacing=0.0)
        world.positions[:] = [[100.0, 100.0, 50.0], [104.0, 100.0, 50.0]]

        world.step(np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]))

        assert not world.drone_blocked.any()


class TestSensing:
    def test_idleness_grows_and_resets_where_the_swarm_looks(self):
        world = SwarmWorld(SwarmConfig(map="clean", n_drones=1, max_ticks=100))
        for _ in range(20):
            world.step(hover(1))

        col, row = world.coverage.position_to_cell(*world.positions[0][:2])
        assert world.coverage.idleness[col, row] == 0.0
        assert world.coverage.mean_idleness() > 0.0

    def test_a_drone_outside_the_altitude_band_sees_nothing(self):
        sensor = SensorSpec(min_scan_altitude=10.0, max_scan_altitude=100.0)
        config = SwarmConfig(map="clean", n_drones=1, sensor=sensor,
                             rewards=only(exploration=1.0, territory=1.0))
        world = SwarmWorld(config)

        world.positions[0, 2] = 200.0  # above the band
        rewards, _ = world.step(hover(1))
        assert rewards[0] == pytest.approx(0.0)

        world.positions[0, 2] = sensor.best_altitude
        rewards, _ = world.step(hover(1))
        assert rewards[0] > 0.0

    def test_cells_under_a_building_are_not_patrollable(self):
        world = SwarmWorld(SwarmConfig(map="city", n_drones=1))
        block = world.map.structures[0]
        col, row = world.coverage.position_to_cell(*block.centroid)
        assert not world.coverage.patrollable[col, row]


class TestCommunication:
    @staticmethod
    def line_of_three(comm_radius: float = 100.0, **overrides) -> SwarmWorld:
        """A - B - C in a row: A and C only reach each other through B."""
        world = SwarmWorld(
            SwarmConfig(map="clean", n_drones=3, comm_radius=comm_radius, **overrides)
        )
        world.reset(seed=0)
        world.positions[:] = [[50.0, 250.0, 60.0], [140.0, 250.0, 60.0], [230.0, 250.0, 60.0]]
        # Forget the spawn-time gossip so every piece of news below is fresh.
        off_diagonal = ~np.eye(3, dtype=bool)
        world.known_age[off_diagonal] = np.inf
        return world

    def test_radio_neighbours_are_symmetric_and_measured_in_3d(self):
        world = SwarmWorld(SwarmConfig(map="clean", n_drones=2, comm_radius=50.0))
        world.positions[:] = [[100.0, 100.0, 50.0], [130.0, 100.0, 50.0]]
        world.step(hover(2))
        assert world.neighbors[0].tolist() == [1]
        assert world.neighbors[1].tolist() == [0]

        world.positions[1] = [100.0, 100.0, 200.0]  # right above, but 150 away
        world.step(hover(2))
        assert world.neighbors[0].size == 0

    def test_news_travels_one_hop_per_tick(self):
        world = self.line_of_three()

        world.step(hover(3))
        assert world.known_age[0, 1] == 0.0  # B is in range of A
        assert math.isinf(world.known_age[0, 2])  # C is not, and B had no news yet

        world.step(hover(3))
        assert world.known_age[0, 2] == 1.0  # relayed by B, one tick old
        assert np.allclose(world.known_positions[0, 2], world.positions[2])

    def test_news_gets_stale_out_of_range(self):
        world = SwarmWorld(SwarmConfig(map="big_clean", n_drones=2, comm_radius=50.0))
        world.reset(seed=0)
        world.positions[:] = [[50.0, 250.0, 60.0], [900.0, 250.0, 60.0]]
        for tick in range(1, 6):
            world.step(hover(2))
            assert world.known_age[0, 1] == tick

    def test_known_drones_reports_positions_and_ages(self):
        world = self.line_of_three()
        world.step(hover(3))
        world.step(hover(3))

        ids, positions, ages = world.known_drones(0)
        assert ids.tolist() == [1, 2]
        assert ages.tolist() == [0.0, 1.0]
        assert np.allclose(positions, world.positions[1:])

    def test_territory_travels_with_the_news(self):
        world = self.line_of_three()
        world.step(hover(3))
        assert np.allclose(world.known_familiarity[0, 1], world.familiarity[1])

    def test_maps_are_merged_on_contact(self):
        world = SwarmWorld(SwarmConfig(map="clean", n_drones=2, comm_radius=1000.0))
        world.reset(seed=0)
        world.belief[0].fill(50.0)
        world.belief[1].fill(5.0)
        world.discovered[0].fill(False)
        world.discovered[1].fill(True)

        world.step(hover(2))

        assert world.belief[0].max() <= 6.0  # the fresher estimate wins
        assert world.discovered[0].all()

    def test_without_communication_a_drone_only_knows_itself(self):
        world = SwarmWorld(SwarmConfig(map="clean", n_drones=3, communication=False))
        world.reset(seed=0)
        for _ in range(3):
            world.step(hover(3))

        off_diagonal = ~np.eye(3, dtype=bool)
        assert np.all(np.isinf(world.known_age[off_diagonal]))
        assert world.known_drones(0)[0].size == 0


class TestTerritory:
    def test_a_hovering_drone_claims_the_ground_below_it(self):
        world = SwarmWorld(SwarmConfig(map="clean", n_drones=1))
        for _ in range(10):
            world.step(hover(1))

        owner = world.owner_map()
        col, row = world.coverage.position_to_cell(*world.positions[0][:2])
        assert owner[col, row] == 0
        assert world.metrics()["claimed_fraction"] > 0.0

    def test_the_most_familiar_drone_owns_a_cell(self):
        world = SwarmWorld(SwarmConfig(map="clean", n_drones=2, claim_threshold=0.5))
        world.familiarity.fill(0.0)
        world.familiarity[0, 3, 3] = 2.0
        world.familiarity[1, 3, 3] = 3.0
        world.familiarity[0, 4, 4] = 0.4  # below the threshold

        owner = world.owner_map()
        assert owner[3, 3] == 1
        assert owner[4, 4] == -1

    def test_claims_fade_once_a_drone_stops_looking(self):
        config = SwarmConfig(map="clean", n_drones=1, familiarity_decay=0.9)
        world = SwarmWorld(config)
        col, row = world.coverage.position_to_cell(*world.positions[0][:2])
        assert world.owner_map()[col, row] == 0

        world.positions[0, 2] = world.map.ceiling  # the camera sees nothing up here
        for _ in range(10):  # 0.9 ** 10 < 0.5
            world.step(hover(1))
        assert world.owner_map()[col, row] == -1


class TestReward:
    def test_every_term_is_exposed_for_inspection(self):
        world = SwarmWorld(SwarmConfig(map="clean", n_drones=2))
        world.step(hover(2))
        assert set(world.reward_terms) == set(REWARD_TERMS)
        for values in world.reward_terms.values():
            assert values.shape == (2,)

    def test_exploring_at_full_speed_pays_about_one_per_tick(self):
        config = SwarmConfig(map="big_clean", n_drones=1, max_ticks=500)
        world = SwarmWorld(config)
        world.positions[0, 2] = config.sensor.best_altitude
        world.step(hover(1))  # the jump to a wider footprint is a one-off

        values = []
        for _ in range(40):
            world.step(np.array([[1.0, 0.0, 0.0]]))
            values.append(world.reward_terms["exploration"][0])
        assert 0.5 < np.mean(values) < 2.0

    def test_exploration_credit_is_shared_not_duplicated(self):
        world = SwarmWorld(SwarmConfig(map="clean", n_drones=3))
        world.positions[:, 2] = world.config.sensor.best_altitude
        seen_before = int(np.count_nonzero(world.coverage.visit_count))

        world.step(hover(3))

        discovered = int(np.count_nonzero(world.coverage.visit_count)) - seen_before
        credited = world.reward_terms["exploration"].sum() * world.frontier_cells
        assert credited == pytest.approx(discovered)

    def test_rewatching_your_own_ground_pays(self):
        world = SwarmWorld(SwarmConfig(map="clean", n_drones=1))
        world.positions[0, 2] = world.config.sensor.best_altitude
        for _ in range(5):
            world.step(hover(1))

        assert world.reward_terms["exploration"][0] == pytest.approx(0.0)
        assert world.reward_terms["territory"][0] > 0.9

    def test_watching_someone_elses_ground_is_penalised(self):
        world = SwarmWorld(SwarmConfig(map="clean", n_drones=2))
        world.familiarity[1].fill(10.0)  # drone 1 owns the whole map
        world.positions[0, 2] = world.config.sensor.best_altitude  # full footprint

        world.step(hover(2))

        assert world.reward_terms["intrusion"][0] > 0.9
        assert world.reward_terms["territory"][0] == pytest.approx(0.0)

    def test_explore_then_settle_is_what_pays(self):
        """The ordering the reward exists to create.

        Hovering together from the start is punished (the drones watch each
        other's ground), roaming forever keeps intruding once the map is known,
        and exploring first and then settling is worth the most.
        """
        ticks = 800

        def total_reward(strategy: str) -> float:
            world = SwarmWorld(SwarmConfig(map="city", n_drones=4, max_ticks=ticks))
            world.reset(seed=0)
            explorer = get_baseline("aim_random_walk")
            explorer.reset(world, seed=0)
            still = get_baseline("hover")
            indices = np.arange(4)

            settled = False
            total = 0.0
            for _ in range(ticks):
                settled = settled or (
                    strategy == "settle" and world.coverage.coverage_fraction() >= 0.97
                )
                policy = still if strategy == "still" or settled else explorer
                rewards, _ = world.step(policy.act(world, indices))
                total += float(rewards.sum())
            return total

        still, settle, roam = (total_reward(s) for s in ("still", "settle", "roam"))
        assert settle > roam > still

    def test_hiding_above_the_rooftops_earns_nothing(self):
        world = SwarmWorld(SwarmConfig(map="city", n_drones=4, max_ticks=100))
        world.reset(seed=0)
        total = 0.0
        for _ in range(100):
            world.positions[:, 2] = world.map.ceiling
            rewards, _ = world.step(hover(4))
            total += float(rewards.sum())
        assert total == pytest.approx(0.0)

    def test_owning_nothing_counts_as_fully_stale_ground(self):
        config = SwarmConfig(map="clean", n_drones=1, claim_threshold=1e9,
                             rewards=only(territory_idleness=1.0))
        world = SwarmWorld(config)
        rewards, _ = world.step(hover(1))
        assert rewards[0] == pytest.approx(-1.0)

    def test_structure_collision_penalty(self):
        config = SwarmConfig(
            map=wall_map(height=math.inf), n_drones=1, max_step=20.0,
            random_building_heights=False, rewards=only(collision=1.0),
        )
        world = SwarmWorld(config)
        rewards, _ = world.step(np.array([[1.0, 0.0, 0.0]]))
        assert rewards[0] == pytest.approx(-1.0)

    def test_altitude_energy_penalty_scales_with_height(self):
        config = SwarmConfig(map="clean", n_drones=1, rewards=only(altitude_energy=1.0))
        world = SwarmWorld(config)
        world.positions[0, 2] = world.map.ceiling
        rewards, _ = world.step(hover(1))
        assert rewards[0] == pytest.approx(-1.0)

    def test_the_previous_whole_map_reward_is_still_available(self):
        """``coverage`` pays more for sweeping ground left stale for longer."""
        config = SwarmConfig(map="big_clean", n_drones=1, rewards=only(coverage=1.0))

        def reward_after_ignoring(ticks: int) -> float:
            world = SwarmWorld(config)
            world.positions[0, 2] = world.map.ceiling  # sees nothing up here
            for _ in range(ticks):
                world.step(hover(1))
            world.positions[0, 2] = config.sensor.best_altitude
            rewards, _ = world.step(hover(1))
            return float(rewards[0])

        assert reward_after_ignoring(100) > reward_after_ignoring(10)


class TestEpisode:
    def test_truncates_at_max_ticks(self):
        world = SwarmWorld(SwarmConfig(map="clean", n_drones=1, max_ticks=5))
        for _ in range(4):
            world.step(hover(1))
            assert not world.truncated
        world.step(hover(1))
        assert world.truncated

    def test_metrics_are_reported_every_tick(self):
        world = SwarmWorld(SwarmConfig(map="clean", n_drones=3))
        _, metrics = world.step(hover(3))
        for key in (
            "tick", "mean_idleness", "max_idleness", "coverage_fraction",
            "claimed_fraction", "intrusion_rate", "blocked_moves", "drone_collisions",
            "mean_speed", "min_separation", "mean_altitude", "mean_neighbors",
        ):
            assert key in metrics
