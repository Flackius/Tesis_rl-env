"""Movement, sensing, communication and reward rules of the shared world."""

from __future__ import annotations

import numpy as np
import pytest

from swarm_env.coverage import SensorSpec
from swarm_env.maps.base import MapParams, Structure
from swarm_env.world import RewardWeights, SwarmConfig, SwarmWorld


def hover(n_drones: int) -> np.ndarray:
    return np.zeros((n_drones, 3), dtype=np.float64)


@pytest.fixture
def open_world() -> SwarmWorld:
    return SwarmWorld(SwarmConfig(map="clean", n_drones=3, max_ticks=50))


class TestReset:
    def test_swarm_spawns_together_like_the_elixir_simulator(self, open_world):
        spawn = np.asarray(open_world.map.spawn_point)
        assert np.allclose(open_world.positions, spawn)

    def test_spawn_jitter_spreads_the_swarm_without_entering_structures(self):
        world = SwarmWorld(SwarmConfig(map="city", n_drones=8, spawn_jitter=40.0))
        world.reset(seed=1)
        assert not np.allclose(world.positions[0], world.positions[1])
        for position in world.positions:
            assert not world.map.is_blocked(position)

    def test_reset_clears_coverage_and_tick_count(self, open_world):
        open_world.step(np.ones((3, 3)))
        open_world.reset(seed=0)
        assert open_world.tick_count == 0
        assert open_world.coverage.coverage_fraction() > 0.0  # initial sweep
        assert open_world.coverage.mean_idleness() == 0.0

    def test_seeding_makes_an_episode_reproducible(self):
        config = SwarmConfig(map="city", n_drones=4, spawn_jitter=25.0, max_ticks=30)
        actions = np.random.default_rng(7).uniform(-1, 1, size=(30, 4, 3))

        trajectories = []
        for _ in range(2):
            world = SwarmWorld(config)
            world.reset(seed=123)
            for action in actions:
                world.step(action)
            trajectories.append(world.positions.copy())

        assert np.array_equal(trajectories[0], trajectories[1])


class TestMovement:
    def test_action_is_scaled_by_the_step_size(self, open_world):
        before = open_world.positions[0].copy()
        actions = hover(3)
        actions[0] = [1.0, 0.0, 0.0]
        open_world.step(actions)
        moved = open_world.positions[0] - before
        assert moved[0] == pytest.approx(open_world.config.max_step)

    def test_actions_are_clipped_to_the_unit_cube(self, open_world):
        before = open_world.positions[0].copy()
        actions = hover(3)
        actions[0] = [50.0, 0.0, 0.0]
        open_world.step(actions)
        moved = open_world.positions[0] - before
        assert moved[0] == pytest.approx(open_world.config.max_step)

    def test_drones_stay_inside_the_flyable_box(self):
        world = SwarmWorld(SwarmConfig(map="clean", n_drones=2, max_ticks=500))
        rng = np.random.default_rng(0)
        for _ in range(300):
            world.step(rng.uniform(-1.0, 1.0, size=(2, 3)))
        assert np.all(world.positions >= world.map.low - 1e-9)
        assert np.all(world.positions <= world.map.high + 1e-9)

    def test_a_blocked_move_leaves_the_drone_in_place(self):
        # One wall right in front of a single drone, as tall as the ceiling.
        map_params = MapParams(
            name="wall",
            width=100,
            height=100,
            ceiling=50,
            spawn_point=(10.0, 50.0, 10.0),
            structures=(
                Structure(id=1, points=((20, 0), (30, 0), (30, 100), (20, 100)), height=1e9),
            ),
        )
        world = SwarmWorld(SwarmConfig(map=map_params, n_drones=1, max_step=20.0))

        before = world.positions[0].copy()
        world.step(np.array([[1.0, 0.0, 0.0]]))

        assert np.allclose(world.positions[0], before)
        assert bool(world.blocked[0])

    def test_a_finite_building_can_be_overflown(self):
        map_params = MapParams(
            name="building",
            width=100,
            height=100,
            ceiling=100,
            spawn_point=(10.0, 50.0, 60.0),
            structures=(
                Structure(id=1, points=((20, 0), (30, 0), (30, 100), (20, 100)), height=40.0),
            ),
        )
        world = SwarmWorld(SwarmConfig(map=map_params, n_drones=1, max_step=20.0))

        world.step(np.array([[1.0, 0.0, 0.0]]))

        assert world.positions[0][0] == pytest.approx(30.0)
        assert not bool(world.blocked[0])


class TestSensingAndCoverage:
    def test_idleness_grows_and_resets_where_the_swarm_looks(self):
        world = SwarmWorld(SwarmConfig(map="clean", n_drones=1, max_ticks=100))
        world.reset(seed=0)

        for _ in range(20):
            world.step(hover(1))

        col, row = world.coverage.position_to_cell(*world.positions[0][:2])
        assert world.coverage.idleness[col, row] == 0.0
        assert world.coverage.mean_idleness() > 0.0

    def test_a_drone_outside_the_altitude_band_sees_nothing(self):
        sensor = SensorSpec(min_scan_altitude=10.0, max_scan_altitude=100.0)
        config = SwarmConfig(map="clean", n_drones=1, sensor=sensor, max_ticks=50)

        world = SwarmWorld(config)
        world.positions[0, 2] = 200.0  # above the band
        rewards, _ = world.step(hover(1))
        assert rewards[0] == pytest.approx(0.0)

        world.positions[0, 2] = sensor.best_altitude
        rewards, _ = world.step(hover(1))
        assert rewards[0] > 0.0

    def test_stacked_drones_split_the_credit(self):
        config = SwarmConfig(map="clean", n_drones=2, max_ticks=50)
        world = SwarmWorld(config)
        world.reset(seed=0)
        world.positions[:, 2] = config.sensor.best_altitude

        for _ in range(30):  # let the ground go stale
            world.step(np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]))

        # Both drones look at exactly the same patch.
        stacked, _ = world.step(hover(2))
        assert stacked[0] == pytest.approx(stacked[1])

        world.reset(seed=0)
        world.positions[:, 2] = config.sensor.best_altitude
        world.positions[1, 0] = world.map.width - 10.0  # far apart
        for _ in range(30):
            world.step(hover(2))
        spread, _ = world.step(hover(2))

        assert spread[0] > stacked[0]

    def test_cells_under_a_building_are_not_patrollable(self):
        world = SwarmWorld(SwarmConfig(map="city", n_drones=1))
        grid = world.coverage
        block = world.map.structures[0]
        col, row = grid.position_to_cell(*block.centroid)
        assert not grid.patrollable[col, row]
        assert grid.n_patrollable < grid.n_cols * grid.n_rows


class TestCommunication:
    def test_neighbors_are_symmetric_and_respect_the_radius(self):
        config = SwarmConfig(map="clean", n_drones=2, detection_radius=50.0)
        world = SwarmWorld(config)

        world.positions[0] = [100.0, 100.0, 50.0]
        world.positions[1] = [130.0, 100.0, 50.0]
        world.step(hover(2))
        assert world.neighbors[0].tolist() == [1]
        assert world.neighbors[1].tolist() == [0]

        world.positions[1] = [300.0, 100.0, 50.0]
        world.step(hover(2))
        assert world.neighbors[0].size == 0

    def test_detection_radius_is_measured_in_3d(self):
        config = SwarmConfig(map="clean", n_drones=2, detection_radius=50.0)
        world = SwarmWorld(config)
        world.positions[0] = [100.0, 100.0, 10.0]
        world.positions[1] = [100.0, 100.0, 200.0]
        world.step(hover(2))
        assert world.neighbors[0].size == 0

    def test_neighbors_merge_the_fresher_belief(self):
        config = SwarmConfig(
            map="clean", n_drones=2, detection_radius=1000.0, share_coverage=True
        )
        world = SwarmWorld(config)
        world.reset(seed=0)

        world.belief[0].fill(50.0)
        world.belief[1].fill(5.0)
        world.step(hover(2))

        # Drone 0 adopts drone 1's fresher (lower) values.
        assert world.belief[0].max() <= 6.0

    def test_sharing_can_be_switched_off(self):
        config = SwarmConfig(
            map="clean", n_drones=2, detection_radius=1000.0, share_coverage=False
        )
        world = SwarmWorld(config)
        world.reset(seed=0)

        world.belief[0].fill(50.0)
        world.belief[1].fill(5.0)
        world.step(hover(2))

        assert world.belief[0].max() > 6.0


class TestReward:
    def test_collision_penalty_is_applied(self):
        map_params = MapParams(
            name="wall",
            width=100,
            height=100,
            ceiling=50,
            spawn_point=(10.0, 50.0, 10.0),
            structures=(
                Structure(id=1, points=((20, 0), (30, 0), (30, 100), (20, 100)), height=1e9),
            ),
        )
        config = SwarmConfig(
            map=map_params,
            n_drones=1,
            max_step=20.0,
            rewards=RewardWeights(coverage=0.0, collision=1.0),
        )
        world = SwarmWorld(config)
        rewards, _ = world.step(np.array([[1.0, 0.0, 0.0]]))
        assert rewards[0] == pytest.approx(-1.0)

    def test_coverage_reward_grows_with_staleness(self):
        """Sweeping ground that has been ignored for longer must pay more."""
        config = SwarmConfig(map="big_clean", n_drones=1, max_ticks=500)

        def reward_after_ignoring(ticks: int) -> float:
            world = SwarmWorld(config)
            world.reset(seed=0)
            # Park above the scanning band: the drone sees nothing while the
            # ground below it goes stale.
            world.positions[0, 2] = world.map.ceiling
            for _ in range(ticks):
                world.step(hover(1))
            # Drop back into the band and sweep once.
            world.positions[0, 2] = config.sensor.best_altitude
            rewards, _ = world.step(hover(1))
            return float(rewards[0])

        assert reward_after_ignoring(100) > reward_after_ignoring(10)

    def test_a_competent_patrol_scores_about_one_per_tick(self):
        """Pin the scale of the coverage term.

        The reward terms have to stay commensurable: an earlier normalisation
        put coverage at ~0.005 per tick against a collision penalty of 0.5, and
        PPO correctly solved *that* reward by climbing above every rooftop —
        where nothing can block it — and never patrolling again. If this range
        moves, the other weights in RewardWeights need to move with it.
        """
        from swarm_env.baselines import get_baseline

        config = SwarmConfig(map="city", n_drones=4, max_ticks=300)
        world = SwarmWorld(config)
        world.reset(seed=0)

        policy = get_baseline("heatmap_walk")
        policy.reset(world, seed=0)
        indices = np.arange(4, dtype=np.int64)

        total = 0.0
        for _ in range(300):
            rewards, _ = world.step(policy.act(world, indices))
            total += float(rewards.sum())

        per_drone_tick = total / (300 * 4)
        assert 0.3 < per_drone_tick < 3.0

    def test_patrolling_beats_hiding_above_the_rooftops(self):
        """The degenerate collision-free strategy must not out-earn patrolling."""
        from swarm_env.baselines import get_baseline

        config = SwarmConfig(map="city", n_drones=4, max_ticks=300)
        indices = np.arange(4, dtype=np.int64)

        def patrol_reward() -> float:
            world = SwarmWorld(config)
            world.reset(seed=0)
            policy = get_baseline("heatmap_walk")
            policy.reset(world, seed=0)
            total = 0.0
            for _ in range(300):
                rewards, _ = world.step(policy.act(world, indices))
                total += float(rewards.sum())
            return total

        def ceiling_reward() -> float:
            """Sit above every rooftop, where no move can ever be blocked."""
            world = SwarmWorld(config)
            world.reset(seed=0)
            total = 0.0
            for _ in range(300):
                world.positions[:, 2] = world.map.ceiling
                rewards, _ = world.step(hover(4))
                total += float(rewards.sum())
            return total

        assert patrol_reward() > ceiling_reward()

    def test_altitude_energy_penalty_scales_with_height(self):
        config = SwarmConfig(
            map="clean",
            n_drones=1,
            rewards=RewardWeights(coverage=0.0, collision=0.0, altitude_energy=1.0),
        )
        world = SwarmWorld(config)
        world.positions[0, 2] = world.map.ceiling
        rewards, _ = world.step(hover(1))
        assert rewards[0] == pytest.approx(-1.0)


class TestEpisode:
    def test_truncates_at_max_ticks(self):
        world = SwarmWorld(SwarmConfig(map="clean", n_drones=1, max_ticks=5))
        for _ in range(4):
            world.step(hover(1))
            assert not world.truncated
        world.step(hover(1))
        assert world.truncated

    def test_metrics_are_reported_every_tick(self, open_world):
        _, metrics = open_world.step(hover(3))
        for key in (
            "tick",
            "mean_idleness",
            "max_idleness",
            "coverage_fraction",
            "blocked_moves",
            "mean_altitude",
            "mean_neighbors",
        ):
            assert key in metrics
