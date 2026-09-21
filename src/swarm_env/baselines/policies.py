"""Classical swarm policies, ported from the Elixir simulator's algorithms.

These are the reference points a trained PPO policy has to beat, and they also
drive the non-learning drones of :class:`~swarm_env.env.SwarmPatrolEnv`.

Each policy is the 3D counterpart of one module under
``lib/simulator/algorithms/impl/``. Two rules are shared by all of them:

* they read only what an Elixir algorithm may read — their own position, the
  static map, their neighbours and their own knowledge store;
* they hold the altitude that maximises sensor coverage
  (:attr:`~swarm_env.coverage.SensorSpec.best_altitude`), which is the natural
  3D reading of a 2D algorithm: keep the camera at its best working height and
  solve the patrol in the plane;
* a move stopped by another drone is handled like a move stopped by a wall:
  the target-seeking policies pick a new target. The Elixir algorithms never
  needed this because their agents are points; without it, two drones heading
  for each other would push against each other forever.

Policies emit **normalised** actions in ``[-1, 1]^3``, the same interface the
learned policy uses, so the two are directly comparable.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from swarm_env.world import SwarmWorld


class BaselinePolicy(ABC):
    """Common interface for the classical policies."""

    name: str = "baseline"

    def __init__(self, seed: int | None = None) -> None:
        self.rng = np.random.default_rng(seed)

    def reset(self, world: SwarmWorld, seed: int | None = None) -> None:
        """Clear per-episode state. Called once per ``env.reset``."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)

    @abstractmethod
    def act(self, world: SwarmWorld, indices: np.ndarray) -> np.ndarray:
        """Actions in ``[-1, 1]^3`` for the drones listed in ``indices``."""

    # --- Shared helpers ---------------------------------------------------

    @staticmethod
    def _to_action(world: SwarmWorld, delta: np.ndarray) -> np.ndarray:
        """Convert a world-space displacement into a normalised action."""
        return np.clip(delta / world.config.step_scale, -1.0, 1.0)

    @staticmethod
    def _altitude_delta(world: SwarmWorld, position: np.ndarray) -> float:
        """Vertical move that pulls the drone toward the best scanning altitude."""
        target = world.config.sensor.best_altitude
        error = target - float(position[2])
        return float(np.clip(error, -world.config.vertical_step, world.config.vertical_step))

    def _horizontal_target_delta(
        self, world: SwarmWorld, position: np.ndarray, target: np.ndarray
    ) -> np.ndarray:
        """Displacement of one step toward ``target``, altitude handled apart."""
        delta = np.zeros(3, dtype=np.float64)
        planar = target[:2] - position[:2]
        distance = float(np.linalg.norm(planar))
        step = world.config.max_step
        if distance > 1e-9:
            delta[:2] = planar / distance * min(step, distance)
        delta[2] = self._altitude_delta(world, position)
        return delta


class StaticPolicy(BaselinePolicy):
    """Never moves — the port of ``Simulator.Algorithms.Static``."""

    name = "static"

    def act(self, world: SwarmWorld, indices: np.ndarray) -> np.ndarray:
        return np.zeros((len(indices), 3), dtype=np.float64)


class HoverPolicy(BaselinePolicy):
    """Holds position but climbs to the best scanning altitude.

    Not part of the Elixir simulator; useful as a floor for the patrol reward,
    since a hovering swarm still refreshes the ground beneath it.
    """

    name = "hover"

    def act(self, world: SwarmWorld, indices: np.ndarray) -> np.ndarray:
        actions = np.zeros((len(indices), 3), dtype=np.float64)
        for slot, i in enumerate(indices):
            delta = np.array(
                [0.0, 0.0, self._altitude_delta(world, world.positions[i])]
            )
            actions[slot] = self._to_action(world, delta)
        return actions


class RandomWalkPolicy(BaselinePolicy):
    """Random step each tick, retried until it does not collide.

    Port of ``Simulator.Algorithms.RandomWalk``, including its ``@max_attempts``
    of 10 and its fallback of standing still when every attempt is blocked.
    """

    name = "random_walk"
    max_attempts = 10

    def act(self, world: SwarmWorld, indices: np.ndarray) -> np.ndarray:
        actions = np.zeros((len(indices), 3), dtype=np.float64)
        step = world.config.max_step

        for slot, i in enumerate(indices):
            position = world.positions[i]
            climb = self._altitude_delta(world, position)

            for _ in range(self.max_attempts):
                delta = np.array(
                    [
                        float(self.rng.uniform(-step, step)),
                        float(self.rng.uniform(-step, step)),
                        climb,
                    ]
                )
                candidate = np.clip(position + delta, world.map.low, world.map.high)
                if not world.map.path_collides(position, candidate):
                    actions[slot] = self._to_action(world, delta)
                    break

        return actions


class AimRandomWalkPolicy(BaselinePolicy):
    """Walks toward a random open point, repicking on arrival or collision.

    Port of ``Simulator.Algorithms.AimRandomWalk``.
    """

    name = "aim_random_walk"
    arrival_threshold = 3.0

    def __init__(self, seed: int | None = None) -> None:
        super().__init__(seed)
        self.targets: dict[int, np.ndarray] = {}

    def reset(self, world: SwarmWorld, seed: int | None = None) -> None:
        super().reset(world, seed)
        self.targets = {}

    def act(self, world: SwarmWorld, indices: np.ndarray) -> np.ndarray:
        actions = np.zeros((len(indices), 3), dtype=np.float64)

        for slot, i in enumerate(indices):
            position = world.positions[i]
            target = self.targets.get(int(i))
            if target is None:
                target = self._new_target(world, position)

            if float(np.linalg.norm(target[:2] - position[:2])) <= self.arrival_threshold:
                target = self._new_target(world, position)

            delta = self._horizontal_target_delta(world, position, target)
            candidate = np.clip(position + delta, world.map.low, world.map.high)

            if world.map.path_collides(position, candidate) or world.drone_blocked[i]:
                target = self._new_target(world, position)
                delta = np.zeros(3, dtype=np.float64)

            self.targets[int(i)] = target
            actions[slot] = self._to_action(world, delta)

        return actions

    def _new_target(self, world: SwarmWorld, position: np.ndarray) -> np.ndarray:
        return world.map.random_open_point(
            self.rng,
            fallback=position,
            altitude=world.config.sensor.best_altitude,
        )


class HeatmapWalkPolicy(BaselinePolicy):
    """Heads for the stalest cell it knows about — the patrol baseline.

    Port of ``Simulator.Algorithms.HeatmapWalk``, rebuilt on top of the
    environment's idleness field: instead of the Elixir rolling window of the
    last 200 visited positions, the drone reads its own belief map (its sweeps
    merged with whatever neighbours shared), and aims at a random point inside
    the stalest cell within ``search_radius``.
    """

    name = "heatmap_walk"
    arrival_threshold = 3.0

    def __init__(self, seed: int | None = None, search_radius: float = 300.0) -> None:
        super().__init__(seed)
        self.search_radius = float(search_radius)
        self.targets: dict[int, np.ndarray] = {}

    def reset(self, world: SwarmWorld, seed: int | None = None) -> None:
        super().reset(world, seed)
        self.targets = {}

    def act(self, world: SwarmWorld, indices: np.ndarray) -> np.ndarray:
        actions = np.zeros((len(indices), 3), dtype=np.float64)

        for slot, i in enumerate(indices):
            position = world.positions[i]
            target = self.targets.get(int(i))

            arrived = target is not None and (
                float(np.linalg.norm(target[:2] - position[:2])) <= self.arrival_threshold
            )
            if target is None or arrived:
                target = self._coolest_target(world, int(i), position)

            delta = self._horizontal_target_delta(world, position, target)
            candidate = np.clip(position + delta, world.map.low, world.map.high)

            if world.map.path_collides(position, candidate) or world.drone_blocked[i]:
                target = self._coolest_target(world, int(i), position)
                delta = np.zeros(3, dtype=np.float64)

            self.targets[int(i)] = target
            actions[slot] = self._to_action(world, delta)

        return actions

    def _coolest_target(
        self, world: SwarmWorld, drone_index: int, position: np.ndarray
    ) -> np.ndarray:
        """Random point inside the stalest patrollable cell within range."""
        grid = world.coverage
        field = world.idleness_field(drone_index)

        radius_cells = max(1, int(self.search_radius // grid.cell_size))
        col, row = grid.position_to_cell(position[0], position[1])
        col_lo = max(0, col - radius_cells)
        col_hi = min(grid.n_cols - 1, col + radius_cells)
        row_lo = max(0, row - radius_cells)
        row_hi = min(grid.n_rows - 1, row + radius_cells)

        window = (slice(col_lo, col_hi + 1), slice(row_lo, row_hi + 1))
        scores = np.where(grid.patrollable[window], field[window], -np.inf)

        if not np.isfinite(scores).any():
            return world.map.random_open_point(
                self.rng, fallback=position, altitude=world.config.sensor.best_altitude
            )

        # Break ties at random so drones with the same belief do not converge.
        best = np.argwhere(scores >= scores.max() - 1e-12)
        pick = best[self.rng.integers(len(best))]
        target_col = int(pick[0]) + col_lo
        target_row = int(pick[1]) + row_lo

        x = (target_col + float(self.rng.random())) * grid.cell_size
        y = (target_row + float(self.rng.random())) * grid.cell_size
        return np.array(
            [
                min(x, world.map.width),
                min(y, world.map.height),
                world.config.sensor.best_altitude,
            ],
            dtype=np.float64,
        )


BASELINE_POLICIES: dict[str, type[BaselinePolicy]] = {
    "static": StaticPolicy,
    "hover": HoverPolicy,
    "random_walk": RandomWalkPolicy,
    "aim_random_walk": AimRandomWalkPolicy,
    "heatmap_walk": HeatmapWalkPolicy,
}


def get_baseline(name: str, **kwargs) -> BaselinePolicy:
    """Instantiate a baseline policy by name."""
    try:
        policy_cls = BASELINE_POLICIES[name]
    except KeyError:
        raise KeyError(
            f"unknown baseline {name!r}; available: {sorted(BASELINE_POLICIES)}"
        ) from None
    return policy_cls(**kwargs)


def available_baselines() -> list[str]:
    """Names of every registered baseline policy."""
    return list(BASELINE_POLICIES)
