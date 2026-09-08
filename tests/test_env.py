"""Gymnasium API compliance and observation layout."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

import swarm_env  # noqa: F401  (registers the env id)
from swarm_env.env import SwarmPatrolEnv
from swarm_env.observations import ObservationSpec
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
        spec = ObservationSpec(patch_size=5, patch_stride=3, n_neighbor_slots=2)
        custom = SwarmPatrolEnv(
            config=SwarmConfig(map="clean", n_drones=2), observation_spec=spec
        )
        expected = 3 + 3 + 3 + 25 + 25 + 8
        assert custom.observations.size == expected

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
        crowded = SwarmPatrolEnv(map="clean", n_drones=3, detection_radius=500.0)
        crowded.reset(seed=0)
        world = crowded.world
        world.positions[0] = [100.0, 100.0, 50.0]
        world.positions[1] = [400.0, 100.0, 50.0]
        world.positions[2] = [110.0, 100.0, 50.0]
        world.neighbors = world._compute_neighbors()

        block = crowded.observations.build(0)[crowded.observations.slice_of("neighbors")]
        # First slot holds the closest drone (index 2, ten units away).
        assert block[0] == pytest.approx(10.0 / 500.0, abs=1e-6)
        assert block[3] == 1.0
        assert block[7] == 1.0  # second slot occupied by the far drone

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
