"""Actors that drive a whole swarm, and the scenario round-trip."""

from __future__ import annotations

import json

import numpy as np
import pytest

from swarm_env.coverage import SensorSpec
from swarm_env.observations import ObservationSpec
from swarm_env.rollout import (
    BaselineActor,
    ModelActor,
    config_from_dict,
    config_to_dict,
    load_run_config,
    make_actor,
    run_config_path,
)
from swarm_env.world import RewardWeights, SwarmConfig, SwarmWorld


def save_untrained_model(path, observation_spec: ObservationSpec | None = None):
    """A PPO model with the right spaces; no training needed to test loading."""
    from stable_baselines3 import PPO

    from swarm_env.vec_env import SwarmPatrolVecEnv

    venv = SwarmPatrolVecEnv(map="clean", n_drones=2, observation_spec=observation_spec)
    PPO("MlpPolicy", venv, n_steps=16, batch_size=16, device="cpu").save(path)
    venv.close()


class TestBaselineActor:
    def test_returns_one_action_per_drone(self):
        world = SwarmWorld(SwarmConfig(map="city", n_drones=5))
        actor = make_actor(world, "heatmap_walk", seed=0)

        assert isinstance(actor, BaselineActor)
        actions = actor(world)
        assert actions.shape == (5, 3)
        assert np.all(np.abs(actions) <= 1.0 + 1e-9)

    def test_reset_makes_episodes_reproducible(self):
        def rollout() -> np.ndarray:
            world = SwarmWorld(SwarmConfig(map="city", n_drones=3, max_ticks=40))
            actor = make_actor(world, "aim_random_walk")
            world.reset(seed=4)
            actor.reset(seed=4)
            for _ in range(40):
                world.step(actor(world))
            return world.positions.copy()

        assert np.array_equal(rollout(), rollout())

    def test_unknown_baseline_is_rejected(self):
        world = SwarmWorld(SwarmConfig(map="clean", n_drones=1))
        with pytest.raises(KeyError):
            make_actor(world, "not_a_policy")


class TestModelActor:
    def test_drives_every_drone_with_the_trained_policy(self, tmp_path):
        model_path = tmp_path / "model.zip"
        save_untrained_model(model_path)

        world = SwarmWorld(SwarmConfig(map="city", n_drones=6))
        actor = make_actor(world, "ppo", model_path=model_path)

        assert isinstance(actor, ModelActor)
        assert actor(world).shape == (6, 3)

    def test_rejects_a_model_built_for_another_observation_size(self, tmp_path):
        model_path = tmp_path / "model.zip"
        save_untrained_model(model_path, ObservationSpec(patch_size=5))

        world = SwarmWorld(SwarmConfig(map="clean", n_drones=2))
        with pytest.raises(ValueError, match="observation values"):
            make_actor(world, "ppo", model_path=model_path)

    def test_ppo_needs_a_model_path(self):
        world = SwarmWorld(SwarmConfig(map="clean", n_drones=1))
        with pytest.raises(ValueError, match="model_path"):
            make_actor(world, "ppo")


class TestScenarioRoundTrip:
    def test_config_survives_json(self):
        config = SwarmConfig(
            map="scattered_islands",
            n_drones=6,
            max_ticks=750,
            spawn_jitter=12.5,
            communication=False,
            drone_radius=3.0,
            comm_radius=80.0,
            building_height_range=(20.0, 60.0),
            sensor=SensorSpec(fov_deg=80.0, max_scan_altitude=100.0),
            rewards=RewardWeights(collision=0.25, altitude_energy=0.1),
        )
        restored = config_from_dict(json.loads(json.dumps(config_to_dict(config))))
        assert restored == config

    def test_unknown_keys_are_ignored(self):
        data = config_to_dict(SwarmConfig())
        data["added_in_a_later_version"] = 1
        assert config_from_dict(data) == SwarmConfig()

    def test_load_run_config_reads_the_file_next_to_the_model(self, tmp_path):
        model_path = tmp_path / "model.zip"
        config = SwarmConfig(map="maze_corridors", n_drones=3)
        run_config_path(model_path).write_text(
            json.dumps({"swarm": config_to_dict(config), "observation_size": 123}),
            encoding="utf-8",
        )
        assert load_run_config(model_path) == config

    def test_load_run_config_without_a_file_returns_none(self, tmp_path):
        assert load_run_config(tmp_path / "model.zip") is None
