"""Gymnasium API compliance and observation layout."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

import swarm_env  # noqa: F401  (registers the env id)
from swarm_env.env import SwarmPatrolEnv
from swarm_env.observations import (
    ANOMALY_FEATURES,
    BASE_FEATURES,
    NEIGHBOR_FEATURES,
    ObservationSpec,
)
from swarm_env.world import SwarmConfig


@pytest.fixture
def env() -> SwarmPatrolEnv:
    return SwarmPatrolEnv(map="clean", n_drones=3, max_ticks=25)


class TestGymnasiumApi:
    def test_passes_the_gymnasium_env_checker(self):
        checked = SwarmPatrolEnv(map="clean", n_drones=2, max_ticks=20)
        check_env(checked, skip_render_check=True)

    def test_registered_id_builds(self):
        made = gym.make(swarm_env.ENV_ID, map="city", n_drones=2, max_ticks=10)
        observation, _ = made.reset(seed=0)
        assert made.observation_space.contains(observation)
        made.close()

    def test_reset_returns_an_observation_inside_the_space(self, env):
        observation, info = env.reset(seed=0)
        assert env.observation_space.contains(observation)
        assert info["drone_index"] == 0

    def test_step_returns_the_five_tuple(self, env):
        env.reset(seed=0)
        observation, reward, terminated, truncated, info = env.step(
            env.action_space.sample()
        )
        assert env.observation_space.contains(observation)
        assert isinstance(reward, float)
        assert terminated is False
        assert truncated is False
        assert "mean_idleness" in info

    def test_episode_truncates_at_max_ticks_and_never_terminates(self):
        short = SwarmPatrolEnv(map="clean", n_drones=1, max_ticks=5)
        short.reset(seed=0)
        for step in range(5):
            _, _, terminated, truncated, _ = short.step(np.zeros(3, dtype=np.float32))
            assert not terminated
            assert truncated == (step == 4)

    def test_same_seed_gives_the_same_rollout(self):
        def rollout() -> list[float]:
            made = SwarmPatrolEnv(map="city", n_drones=3, max_ticks=20, spawn_jitter=20.0)
            made.reset(seed=42)
            rng = np.random.default_rng(0)
            return [
                float(made.step(rng.uniform(-1, 1, size=3).astype(np.float32))[1])
                for _ in range(20)
            ]

        assert rollout() == pytest.approx(rollout())


class TestObservationLayout:
    def test_size_matches_the_declared_blocks(self, env):
        observation, _ = env.reset(seed=0)
        expected = sum(length for _, length in env.observations.layout.values())
        assert observation.shape == (expected,)

    def test_custom_spec_changes_the_size(self):
        spec = ObservationSpec(
            patch_size=5, patch_stride=3, n_neighbor_slots=2, n_anomaly_slots=1
        )
        custom = SwarmPatrolEnv(
            config=SwarmConfig(map="clean", n_drones=2), observation_spec=spec
        )
        # 11 own-state values, five 5x5 patches, two neighbour slots, one
        # anomaly slot and the base station.
        expected = (
            11 + 5 * 25 + 2 * len(NEIGHBOR_FEATURES)
            + len(ANOMALY_FEATURES) + len(BASE_FEATURES)
        )
        assert custom.observations.size == expected

    def test_without_anomalies_the_observation_keeps_its_old_size(self):
        plain = SwarmPatrolEnv(config=SwarmConfig(map="city", anomalies=None))
        assert plain.observations.size == 288
        assert "anomalies" not in plain.observations.layout

    def test_position_block_maps_the_flyable_box_to_minus_one_one(self, env):
        env.reset(seed=0)
        world = env.world
        world.positions[0] = world.map.low
        low_obs = env.observations.build(0)
        assert low_obs[env.observations.slice_of("position")] == pytest.approx(
            [-1.0, -1.0, -1.0]
        )

        world.positions[0] = world.map.high
        high_obs = env.observations.build(0)
        assert high_obs[env.observations.slice_of("position")] == pytest.approx(
            [1.0, 1.0, 1.0]
        )

    def test_neighbor_slots_are_empty_when_nobody_is_in_range(self):
        alone = SwarmPatrolEnv(map="big_clean", n_drones=1, max_ticks=10)
        observation, _ = alone.reset(seed=0)
        assert np.all(observation[alone.observations.slice_of("neighbors")] == 0.0)

    def test_neighbor_slots_fill_nearest_first(self):
        crowded = SwarmPatrolEnv(map="clean", n_drones=3, comm_radius=500.0, companion_policy="static")
        crowded.reset(seed=0)
        world = crowded.world
        world.positions[:] = [[100.0, 100.0, 50.0], [400.0, 100.0, 50.0], [120.0, 100.0, 50.0]]
        crowded.step(np.zeros(3, dtype=np.float32))  # a round of gossip at these spots

        width = len(NEIGHBOR_FEATURES)
        block = crowded.observations.build(0)[crowded.observations.slice_of("neighbors")]
        first, second = block[:width], block[width : 2 * width]
        diagonal = float(np.linalg.norm(world.map.extent))

        # Nearest first: drone 2, twenty units along +x.
        assert first[:3].tolist() == pytest.approx([1.0, 0.0, 0.0])
        assert first[3] == pytest.approx(20.0 / diagonal)
        assert first[-1] == 1.0 and second[-1] == 1.0
        assert second[3] > first[3]

    def test_contact_feature_warns_before_bodies_touch(self):
        env = SwarmPatrolEnv(map="clean", n_drones=2, comm_radius=500.0, companion_policy="static")
        env.reset(seed=0)
        world = env.world
        contact = NEIGHBOR_FEATURES.index("contact")
        width = len(NEIGHBOR_FEATURES)

        def contact_at(distance: float) -> float:
            world.positions[:] = [[100.0, 100.0, 50.0], [100.0 + distance, 100.0, 50.0]]
            env.step(np.zeros(3, dtype=np.float32))
            block = env.observations.build(0)[env.observations.slice_of("neighbors")]
            return float(block[:width][contact])

        body = 2 * world.config.drone_radius
        assert contact_at(body) == pytest.approx(1.0)
        assert contact_at(2 * body) == pytest.approx(0.5)
        assert contact_at(10 * body) == pytest.approx(0.0)

    def test_news_from_out_of_range_drones_shows_its_age(self):
        env = SwarmPatrolEnv(map="big_clean", n_drones=2, comm_radius=50.0, companion_policy="static")
        env.reset(seed=0)
        world = env.world
        world.positions[1] = [900.0, 250.0, 50.0]  # far away, after the spawn gossip
        for _ in range(10):
            env.step(np.zeros(3, dtype=np.float32))

        staleness = NEIGHBOR_FEATURES.index("staleness")
        block = env.observations.build(0)[env.observations.slice_of("neighbors")]
        assert block[staleness] == pytest.approx(10.0 / world.config.max_idleness)
        present = NEIGHBOR_FEATURES.index("present")
        assert block[present] == 1.0  # still reported: the drone knows it exists

    def test_contact_block_says_when_a_wall_stopped_the_drone(self):
        from swarm_env.maps.base import MapParams, Structure

        wall = MapParams(
            name="wall", width=100, height=100, ceiling=100, spawn_point=(10.0, 50.0, 30.0),
            structures=(Structure(id=1, points=((20, 0), (30, 0), (30, 100), (20, 100))),),
        )
        env = SwarmPatrolEnv(map=wall, n_drones=1, max_step=20.0)
        env.reset(seed=0)
        contact = env.observations.slice_of("contact")

        observation, *_ = env.step(np.array([1.0, 0.0, 0.0], dtype=np.float32))
        assert observation[contact].tolist() == [1.0, 0.0]

        observation, *_ = env.step(np.array([-1.0, 0.0, 0.0], dtype=np.float32))
        assert observation[contact].tolist() == [0.0, 0.0]

    def test_unexplored_patch_marks_ground_nobody_has_seen(self):
        env = SwarmPatrolEnv(map="big_clean", n_drones=1)
        observation, _ = env.reset(seed=0)
        patch = observation[env.observations.slice_of("unexplored_patch")]
        centre = len(patch) // 2

        assert patch[centre] == pytest.approx(0.0)  # right under the drone
        assert patch.max() == pytest.approx(1.0)  # the far edge of the window

    def test_territory_patches_split_mine_from_theirs(self):
        env = SwarmPatrolEnv(map="clean", n_drones=2, comm_radius=1000.0, companion_policy="static")
        env.reset(seed=0)
        world = env.world
        world.familiarity[1].fill(10.0)  # drone 1 owns everything...
        world.familiarity[0].fill(0.0)
        world.positions[0] = [100.0, 100.0, 60.0]
        world.positions[1] = [400.0, 400.0, 60.0]
        env.step(np.zeros(3, dtype=np.float32))  # ...and drone 0 hears about it

        observation = env.observations.build(0)
        theirs = observation[env.observations.slice_of("others_territory_patch")]
        mine = observation[env.observations.slice_of("own_territory_patch")]
        assert theirs.max() > 0.5
        assert mine.max() < theirs.max()

    def test_skyline_block_is_relative_to_the_drone_altitude(self):
        city = SwarmPatrolEnv(map="city", n_drones=1)
        city.reset(seed=0)
        world = city.world
        block = world.map.structures[0]
        cx, cy = block.centroid

        world.positions[0] = [cx, cy, 10.0]
        below = city.observations.build(0)[city.observations.slice_of("skyline_patch")]

        world.positions[0] = [cx, cy, world.map.ceiling]
        above = city.observations.build(0)[city.observations.slice_of("skyline_patch")]

        assert below.max() > 0.0  # the building towers over the drone
        assert above.max() <= 0.0  # everything is below it

    def test_layout_description_lists_every_block(self, env):
        description = env.observation_layout()
        for block in env.observations.layout:
            assert block in description


class TestCompanionSwarm:
    def test_companion_drones_actually_fly(self):
        env = SwarmPatrolEnv(
            map="clean", n_drones=3, max_ticks=50, companion_policy="heatmap_walk"
        )
        env.reset(seed=0)
        start = env.world.positions[1:].copy()
        for _ in range(20):
            env.step(np.zeros(3, dtype=np.float32))
        assert not np.allclose(env.world.positions[1:], start)

    def test_single_drone_needs_no_companion(self):
        env = SwarmPatrolEnv(map="clean", n_drones=1)
        assert env.companion is None
        env.reset(seed=0)
        env.step(np.zeros(3, dtype=np.float32))
