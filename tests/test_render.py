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
    world = SwarmWorld(SwarmConfig(map="city", n_drones=3, comm_radius=500.0))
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


def test_top_layout_skips_the_3d_and_metrics_panels(world):
    from swarm_env.render import WorldRenderer

    renderer = WorldRenderer(world, layout="top")
    assert renderer.view3d is None and renderer.metrics is None
    assert renderer.to_rgb().ndim == 3
    renderer.close()


def test_unknown_layout_is_rejected(world):
    from swarm_env.render import WorldRenderer

    with pytest.raises(ValueError):
        WorldRenderer(world, layout="side")


def test_views_follow_the_world_after_update(world):
    from swarm_env.render import WorldRenderer

    renderer = WorldRenderer(world)
    world.step(np.ones((3, 3)))
    renderer.update()

    assert np.allclose(renderer.top.drones.get_offsets(), world.positions[:, :2])
    xs, ys, zs = renderer.view3d.drones._offsets3d
    assert np.allclose(np.column_stack([xs, ys, zs]), world.positions)
    assert renderer.metrics.ticks[-1] == world.tick_count
    renderer.close()


def test_metrics_trace_restarts_with_a_new_episode(world):
    from swarm_env.render import WorldRenderer

    renderer = WorldRenderer(world)
    for _ in range(5):
        world.step(np.zeros((3, 3)))
        renderer.update()
    assert len(renderer.metrics.ticks) > 1

    world.reset(seed=1)
    renderer.update()
    assert renderer.metrics.ticks == [0]
    renderer.close()


def test_footprint_hides_when_the_camera_is_out_of_band(world):
    from swarm_env.render import WorldRenderer

    renderer = WorldRenderer(world)
    world.positions[0, 2] = world.map.ceiling  # above the scanning band
    renderer.update()

    assert not renderer.top.footprints[0].get_visible()
    assert not renderer.view3d.rings[0].get_visible()
    renderer.close()


def test_territory_view_paints_each_owner_in_its_drone_colour(world):
    from swarm_env.render import WorldRenderer

    renderer = WorldRenderer(world, layout="top")
    image = renderer.top._territory_rgba()
    owner = world.owner_map()
    unexplored = world.coverage.visit_count == 0

    # The image is (row, col); an owned cell uses its owner's lightened colour.
    col, row = np.argwhere(owner >= 0)[0]
    assert np.allclose(image[row, col], renderer.top.palette[owner[col, row]])
    # Unexplored ground has its own entry, right after the drone colours.
    col, row = np.argwhere(unexplored)[0]
    assert np.allclose(image[row, col], renderer.top.palette[world.n_drones])
    renderer.close()


def test_idleness_view_is_still_available(world):
    from swarm_env.render import WorldRenderer

    renderer = WorldRenderer(world, top_view="idleness")
    assert renderer.to_rgb().ndim == 3
    renderer.close()


def test_unknown_top_view_is_rejected(world):
    from swarm_env.render import WorldRenderer

    with pytest.raises(ValueError):
        WorldRenderer(world, top_view="heat")


def test_buildings_are_redrawn_when_a_reset_changes_the_roofs(world):
    from swarm_env.render import WorldRenderer

    renderer = WorldRenderer(world)
    old_prisms = renderer.view3d._buildings
    old_shade = tuple(renderer.top.buildings[0].get_facecolor())

    world.reset(seed=99)  # new random roof heights
    renderer.update()

    assert renderer.view3d._buildings is not old_prisms
    assert tuple(renderer.top.buildings[0].get_facecolor()) != old_shade
    renderer.close()
