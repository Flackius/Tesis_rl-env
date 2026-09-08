"""The SB3 vectorised environment: one shared world, one sub-env per drone."""

from __future__ import annotations

import numpy as np
import pytest

from swarm_env.vec_env import SwarmPatrolVecEnv


@pytest.fixture
def venv() -> SwarmPatrolVecEnv:
    env = SwarmPatrolVecEnv(map="clean", n_drones=4, max_ticks=20, seed=0)
    yield env
    env.close()


class TestVecEnvApi:
    def test_one_sub_environment_per_drone(self, venv):
        assert venv.num_envs == 4
        observations = venv.reset()
        assert observations.shape == (4, venv.observation_space.shape[0])

    def test_step_returns_one_entry_per_drone(self, venv):
        venv.reset()
        actions = np.zeros((4, 3), dtype=np.float32)
        observations, rewards, dones, infos = venv.step(actions)

        assert observations.shape == (4, venv.observation_space.shape[0])
        assert rewards.shape == (4,)
        assert dones.shape == (4,)
        assert len(infos) == 4
        assert all(info["drone_index"] == i for i, info in enumerate(infos))

    def test_observations_stay_inside_the_declared_space(self, venv):
        observations = venv.reset()
        rng = np.random.default_rng(0)
        for _ in range(20):
            observations, _, _, _ = venv.step(rng.uniform(-1, 1, size=(4, 3)))
            for observation in observations:
                assert venv.observation_space.contains(observation.astype(np.float32))

    def test_drones_share_one_world_so_they_reset_together(self, venv):
        venv.reset()
        actions = np.zeros((4, 3), dtype=np.float32)
        for _ in range(19):
            _, _, dones, _ = venv.step(actions)
            assert not dones.any()

        _, _, dones, infos = venv.step(actions)
        assert dones.all()
        for info in infos:
            assert info["TimeLimit.truncated"] is True
            assert "terminal_observation" in info
            assert "episode" in info

    def test_auto_reset_returns_a_fresh_world(self, venv):
        venv.reset()
        actions = np.zeros((4, 3), dtype=np.float32)
        for _ in range(20):
            venv.step(actions)
        assert venv.world.tick_count == 0

    def test_seed_is_applied_on_the_next_reset(self):
        def rollout(seed: int) -> np.ndarray:
            env = SwarmPatrolVecEnv(map="city", n_drones=3, max_ticks=15, spawn_jitter=20.0)
            env.seed(seed)
            env.reset()
            rng = np.random.default_rng(1)
            rewards = []
            for _ in range(10):
                rewards.append(env.step(rng.uniform(-1, 1, size=(3, 3)))[1])
            env.close()
            return np.asarray(rewards)

        assert np.allclose(rollout(11), rollout(11))
        assert not np.allclose(rollout(11), rollout(22))

    def test_attribute_plumbing(self, venv):
        assert venv.get_attr("num_envs") == [4] * 4
        assert venv.env_is_wrapped(object) == [False] * 4
        assert len(venv.env_method("metrics")) == 4


class TestPpoIntegration:
    def test_ppo_learns_without_error(self, venv):
        from stable_baselines3 import PPO

        model = PPO(
            "MlpPolicy",
            venv,
            n_steps=32,
            batch_size=32,
            n_epochs=1,
            verbose=0,
            device="cpu",
        )
        model.learn(total_timesteps=128)

        observations = venv.reset()
        actions, _ = model.predict(observations, deterministic=True)
        assert actions.shape == (4, 3)
