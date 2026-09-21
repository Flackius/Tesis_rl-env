"""The classical policies ported from the Elixir algorithms."""

from __future__ import annotations

import numpy as np
import pytest

from swarm_env.baselines import available_baselines, get_baseline
from swarm_env.world import SwarmConfig, SwarmWorld

ALL_INDICES = np.arange(4, dtype=np.int64)


def run(policy_name: str, ticks: int = 200, **overrides) -> SwarmWorld:
    config = SwarmConfig(map="city", n_drones=4, max_ticks=ticks, **overrides)
    world = SwarmWorld(config)
    world.reset(seed=0)

    policy = get_baseline(policy_name)
    policy.reset(world, seed=0)

    for _ in range(ticks):
        world.step(policy.act(world, ALL_INDICES))
    return world


@pytest.mark.parametrize("name", sorted(available_baselines()))
class TestEveryBaseline:
    def test_produces_valid_actions(self, name):
        world = SwarmWorld(SwarmConfig(map="city", n_drones=4))
        policy = get_baseline(name)
        policy.reset(world, seed=0)

        actions = policy.act(world, ALL_INDICES)
        assert actions.shape == (4, 3)
        assert np.all(np.abs(actions) <= 1.0 + 1e-9)

    def test_keeps_drones_inside_the_map_and_out_of_buildings(self, name):
        world = run(name, ticks=120)
        assert np.all(world.positions >= world.map.low - 1e-9)
        assert np.all(world.positions <= world.map.high + 1e-9)
        for position in world.positions:
            assert not world.map.is_blocked(position)


class TestBehaviour:
    def test_static_never_moves(self):
        world = SwarmWorld(SwarmConfig(map="city", n_drones=4))
        world.reset(seed=0)
        start = world.positions.copy()
        policy = get_baseline("static")
        for _ in range(50):
            world.step(policy.act(world, ALL_INDICES))
        assert np.allclose(world.positions, start)

    def test_hover_climbs_to_the_best_scanning_altitude(self):
        world = run("hover", ticks=60)
        best = world.config.sensor.best_altitude
        assert world.positions[:, 2] == pytest.approx(best, abs=1e-6)

    def test_moving_baselines_leave_the_spawn_point(self):
        for name in ("random_walk", "aim_random_walk", "heatmap_walk"):
            world = run(name, ticks=120)
            spawn = np.asarray(world.map.spawn_point)
            distances = np.linalg.norm(world.positions[:, :2] - spawn[:2], axis=1)
            assert distances.max() > 20.0, name

    def test_heatmap_walk_patrols_better_than_random_walk(self):
        heatmap = run("heatmap_walk", ticks=400)
        random_walk = run("random_walk", ticks=400)

        assert heatmap.coverage.coverage_fraction() > random_walk.coverage.coverage_fraction()
        assert heatmap.coverage.mean_idleness() < random_walk.coverage.mean_idleness()

    def test_unknown_baseline_is_rejected(self):
        with pytest.raises(KeyError):
            get_baseline("not_a_policy")
