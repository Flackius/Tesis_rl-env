"""The renderer is optional, but it must not crash when it is used."""

from __future__ import annotations

import numpy as np
import pytest

from swarm_env.env import SwarmPatrolEnv
from swarm_env.world import SwarmConfig, SwarmWorld

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")


@pytest.fixture
def world() -> SwarmWorld:
    world = SwarmWorld(SwarmConfig(map="city", n_drones=3, detection_radius=500.0))
    world.reset(seed=0)
    for _ in range(10):
        world.step(np.random.default_rng(0).uniform(-1, 1, size=(3, 3)))
    return world


def test_draws_an_rgb_frame(world):
    from swarm_env.render import WorldRenderer

    renderer = WorldRenderer(world)
    frame = renderer.draw("rgb_array")
    renderer.close()

    assert frame.ndim == 3
    assert frame.shape[2] == 3
    assert frame.dtype == np.uint8


def test_handles_infinite_walls_and_blocked_drones():
    from swarm_env.render import WorldRenderer

    world = SwarmWorld(SwarmConfig(map="indoor_rooms", n_drones=2, max_step=40.0))
    world.reset(seed=0)
    world.step(np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]))

    renderer = WorldRenderer(world)
    frame = renderer.draw("rgb_array")
    renderer.close()
    assert frame.size > 0


def test_env_render_mode_returns_frames():
    env = SwarmPatrolEnv(map="clean", n_drones=2, render_mode="rgb_array")
    env.reset(seed=0)
    env.step(np.zeros(3, dtype=np.float32))

    frame = env.render()
    env.close()
    assert frame is not None and frame.ndim == 3


def test_render_returns_nothing_without_a_render_mode():
    env = SwarmPatrolEnv(map="clean", n_drones=1)
    env.reset(seed=0)
    assert env.render() is None
    env.close()
