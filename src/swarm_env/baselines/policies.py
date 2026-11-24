"""Classical policies, ported from the Elixir simulator's algorithms.

They are the baselines the trained policy is compared against, and they fly the
other drones in :class:`~swarm_env.env.SwarmPatrolEnv`. Each one mirrors a module
in ``lib/simulator/algorithms/impl/``, with three adjustments for 3D:

* they only use what an Elixir algorithm can use: own position, the map,
  neighbours and own memory;
* they fly at the best camera altitude and solve the rest in the plane;
* when another drone blocks them they pick a new target, as they already do
  for walls. Elixir agents are points and never block each other, so without
  this two drones heading at each other would stay stuck.

Actions are normalised to ``[-1, 1]^3``, the same format as the learned policy.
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
        """One horizontal step toward ``target``, plus the altitude correction."""
        delta = np.zeros(3, dtype=np.float64)
        planar = target[:2] - position[:2]
        distance = float(np.linalg.norm(planar))
        step = world.config.max_step
        if distance > 1e-9:
            delta[:2] = planar / distance * min(step, distance)
        delta[2] = self._altitude_delta(world, position)
        return delta


class StaticPolicy(BaselinePolicy):
    """Never moves. Port of ``Simulator.Algorithms.Static``."""

    name = "static"

    def act(self, world: SwarmWorld, indices: np.ndarray) -> np.ndarray:
        return np.zeros((len(indices), 3), dtype=np.float64)


class HoverPolicy(BaselinePolicy):
    """Stays in place and only climbs to the best camera altitude.

    Not in the Elixir simulator. Useful as a "does nothing" reference.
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
    """Random step each tick, retried up to 10 times if it would hit a wall.

    Port of ``Simulator.Algorithms.RandomWalk``; stays still if every try fails.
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
    """Flies to a random point, and picks a new one on arrival or when blocked.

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
    """Flies to the stalest cell it knows about within ``search_radius``.

    Port of ``Simulator.Algorithms.HeatmapWalk``. The Elixir version remembers
    the last 200 visited positions; this one reads the drone's idleness belief
    (own sightings plus what neighbours shared), which holds the same idea.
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


class HeatmapRespondPolicy(HeatmapWalkPolicy):
    """``heatmap_walk`` plus a scripted answer to anomalies.

    A drone that is responsible for an anomaly (its tracker, or the closest
    drone when nobody tracks it) flies over it and follows it; the others keep
    patrolling. After a handoff the old tracker goes back to patrolling too.
    When the drone is over the last known position and the anomaly is not
    there any more, it gives up. Not in the Elixir simulator: it is the
    hand-written reference for the response part of the task.
    """

    name = "heatmap_respond"
    lost_after = 3.0

    def act(self, world: SwarmWorld, indices: np.ndarray) -> np.ndarray:
        actions = super().act(world, indices)
        if world.anomalies is None:
            return actions

        for slot, i in enumerate(indices):
            position = world.positions[i]
            target = self._anomaly_target(world, int(i), position)
            if target is None:
                continue

            delta = self._horizontal_target_delta(world, position, target)
            candidate = np.clip(position + delta, world.map.low, world.map.high)
            if not world.map.path_collides(position, candidate):
                actions[slot] = self._to_action(world, delta)
        return actions

    def _anomaly_target(
        self, world: SwarmWorld, drone_index: int, position: np.ndarray
    ) -> np.ndarray | None:
        """Nearest anomaly this drone should answer, at scanning altitude."""
        positions, ages, responsible = world.known_anomalies(drone_index)
        if ages.size == 0:
            return None

        distances = np.linalg.norm(positions - position[:2], axis=1)
        camera = world.config.sensor.radius(float(position[2]))
        # Looking at the spot and not seeing it: the anomaly has moved on or left.
        lost = (distances <= 0.5 * camera) & (ages >= self.lost_after)
        candidates = np.nonzero(responsible & ~lost)[0]
        if candidates.size == 0:
            return None

        k = candidates[np.argmin(distances[candidates])]
        return np.array(
            [positions[k, 0], positions[k, 1], world.config.sensor.best_altitude],
            dtype=np.float64,
        )


class HeatmapGroupPolicy(HeatmapRespondPolicy):
    """``heatmap_respond`` that keeps several anomalies in view when it can.

    The drone sticks to one anomaly, its focus, and also aims to keep in view
    every other anomaly it answers for, has in view and that fits in the
    camera together with the focus: it flies over the middle of the group. An
    anomaly that walks off so the group no longer fits is let go and the drone
    stays with its focus, so one escaping never costs it the others. Not in the Elixir
    simulator: the hand-written reference for several intruders at once.

    Args:
        fit: share of the camera radius the group must fit in around its
            middle, leaving a margin for the anomalies to keep walking.
        refocus: farthest the focus can be from where it was last tick and
            still count as the same one (anomalies walk 1.5 per tick).
    """

    name = "heatmap_group"

    def __init__(self, seed: int | None = None, fit: float = 0.8, refocus: float = 20.0) -> None:
        super().__init__(seed)
        self.fit = float(fit)
        self.refocus = float(refocus)
        self.focus: dict[int, np.ndarray] = {}

    def reset(self, world: SwarmWorld, seed: int | None = None) -> None:
        super().reset(world, seed)
        self.focus = {}

    def _anomaly_target(
        self, world: SwarmWorld, drone_index: int, position: np.ndarray
    ) -> np.ndarray | None:
        positions, ages, responsible = world.known_anomalies(drone_index)
        if ages.size == 0:
            self.focus.pop(drone_index, None)
            return None

        distances = np.linalg.norm(positions - position[:2], axis=1)
        camera = world.config.sensor.radius(float(position[2]))
        lost = (distances <= 0.5 * camera) & (ages >= self.lost_after)
        candidates = np.nonzero(responsible & ~lost)[0]
        if candidates.size == 0:
            self.focus.pop(drone_index, None)
            return None

        # Keep the same focus while it is still there; otherwise the nearest.
        focus = candidates[np.argmin(distances[candidates])]
        previous = self.focus.get(drone_index)
        if previous is not None:
            moved = np.linalg.norm(positions[candidates] - previous, axis=1)
            if moved.min() <= self.refocus:
                focus = candidates[np.argmin(moved)]
        self.focus[drone_index] = positions[focus].copy()

        # Grow the group from the focus, nearest first, while it still fits.
        # Only anomalies seen just now join: one that already left the camera
        # is somewhere past its last known spot, and holding that spot in view
        # would only drag the drone away from the focus.
        reach = self.fit * world.config.sensor.radius(world.config.sensor.best_altitude)
        group = [focus]
        others = candidates[(candidates != focus) & (ages[candidates] < self.lost_after)]
        for k in others[np.argsort(np.linalg.norm(positions[others] - positions[focus], axis=1))]:
            trial = positions[group + [k]]
            middle = trial.mean(axis=0)
            if np.linalg.norm(trial - middle, axis=1).max() <= reach:
                group.append(k)

        middle = positions[group].mean(axis=0)
        return np.array([middle[0], middle[1], world.config.sensor.best_altitude], dtype=np.float64)


BASELINE_POLICIES: dict[str, type[BaselinePolicy]] = {
    "static": StaticPolicy,
    "hover": HoverPolicy,
    "random_walk": RandomWalkPolicy,
    "aim_random_walk": AimRandomWalkPolicy,
    "heatmap_walk": HeatmapWalkPolicy,
    "heatmap_respond": HeatmapRespondPolicy,
    "heatmap_group": HeatmapGroupPolicy,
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
