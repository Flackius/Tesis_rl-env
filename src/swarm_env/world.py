"""The 3D swarm world: drones, movement, communication and patrol reward.

This is the simulation proper — no Gymnasium, no Stable-Baselines3. The RL
wrappers in :mod:`swarm_env.env` and :mod:`swarm_env.vec_env` only translate
between this world and the learning libraries.

Semantics kept from the Elixir Swarm Simulator:

* drones are point agents that all spawn at the map's ``spawn_point``;
* a move is rejected outright when it would collide with a structure — the
  drone stays where it is, exactly like ``RandomWalk`` exhausting its attempts;
* positions are clamped to the map bounds rather than wrapped;
* two drones are neighbours when they are within ``detection_radius``, the role
  of ``Simulator.Environment.ProximityDetector``;
* neighbours exchange what they know about the map, mirroring
  ``CommunicationRelay`` + ``KnowledgeStore`` — here the knowledge is the
  drone's own idleness estimate, and merging keeps the fresher value.

Differences, all deliberate:

* the Elixir version runs every agent, the proximity detector and the relay on
  independent 30 ms timers; here one ``tick`` advances everything synchronously,
  which is what makes the environment reproducible for RL;
* movement is a continuous velocity command instead of an algorithm's decision.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from swarm_env.coverage import CoverageGrid, SensorSpec
from swarm_env.maps import MapParams, get_map


@dataclass(frozen=True)
class RewardWeights:
    """Weights of the patrol reward terms.

    Attributes:
        coverage: gain for refreshing stale ground, the main learning signal.
            The underlying term is ~1 per tick for a competent patrol, so the
            other weights are read against that unit.
        collision: penalty applied on a tick whose move was rejected.
        step: constant per-tick penalty (off by default — idleness already
            pressures the policy to keep moving).
        altitude_energy: penalty proportional to normalised altitude, for
            experiments where climbing should cost battery.
        global_idleness: penalty proportional to the swarm-wide mean normalised
            idleness, shared by every drone. A cooperative term: off by default
            so credit assignment stays local.
    """

    coverage: float = 1.0
    collision: float = 0.5
    step: float = 0.0
    altitude_energy: float = 0.0
    global_idleness: float = 0.0


@dataclass(frozen=True)
class SwarmConfig:
    """Everything that defines a patrol scenario.

    Attributes:
        map: registry name (see :func:`swarm_env.maps.available_maps`) or a
            :class:`~swarm_env.maps.base.MapParams` instance.
        n_drones: swarm size.
        max_step: largest horizontal displacement per tick, in map units. The
            default matches the ``@step_size`` of the Elixir ``HeatmapWalk``.
        max_vertical_step: largest altitude change per tick; defaults to
            ``max_step``.
        detection_radius: drone-to-drone sensing/communication range. The
            default is the simulator's ``:detection_radius``.
        cell_size: side of a ground coverage cell; the default matches the
            ``@cell_size`` of ``HeatmapWalk``.
        max_idleness: idleness cap, in ticks, used to normalise the reward.
        max_ticks: episode length; a patrol never terminates, it truncates.
        sensor: downward camera model shared by every drone.
        rewards: reward term weights.
        spawn_jitter: radius of a uniform perturbation applied to each drone's
            spawn position. ``0`` reproduces the Elixir behaviour of spawning
            the whole swarm on the same point.
        share_coverage: whether neighbours merge their idleness estimates.
        local_belief: when ``True`` (default) each drone observes only its own
            merged estimate of the map; when ``False`` every drone reads the
            true global idleness field, which is a useful ablation but breaks
            the simulator's local-information rule.
    """

    map: str | MapParams = "city"
    n_drones: int = 4
    max_step: float = 5.0
    max_vertical_step: float | None = None
    detection_radius: float = 50.0
    cell_size: float = 20.0
    max_idleness: float = 200.0
    max_ticks: int = 1000
    sensor: SensorSpec = field(default_factory=SensorSpec)
    rewards: RewardWeights = field(default_factory=RewardWeights)
    spawn_jitter: float = 0.0
    share_coverage: bool = True
    local_belief: bool = True

    def __post_init__(self) -> None:
        if self.n_drones < 1:
            raise ValueError("n_drones must be >= 1")
        if self.max_step <= 0:
            raise ValueError("max_step must be positive")
        if self.max_ticks < 1:
            raise ValueError("max_ticks must be >= 1")

    @property
    def vertical_step(self) -> float:
        return float(self.max_vertical_step if self.max_vertical_step is not None else self.max_step)

    @property
    def step_scale(self) -> np.ndarray:
        """Per-axis scaling from a normalised action to a displacement."""
        return np.array(
            [self.max_step, self.max_step, self.vertical_step], dtype=np.float64
        )

    def with_(self, **changes: Any) -> "SwarmConfig":
        """Return a copy with the given fields replaced."""
        return replace(self, **changes)


class SwarmWorld:
    """A patrol scenario: ``n_drones`` flying over one map, tick by tick."""

    def __init__(self, config: SwarmConfig | None = None) -> None:
        self.config = config or SwarmConfig()
        self.map: MapParams = get_map(self.config.map)
        self.coverage = CoverageGrid(
            self.map,
            cell_size=self.config.cell_size,
            max_idleness=self.config.max_idleness,
        )
        self.cells_per_scan = self.coverage.cells_per_scan(self.config.sensor)

        self.n_drones = self.config.n_drones
        self.positions = np.zeros((self.n_drones, 3), dtype=np.float64)
        self.velocities = np.zeros((self.n_drones, 3), dtype=np.float64)
        self.blocked = np.zeros(self.n_drones, dtype=bool)
        self.belief = np.zeros(
            (self.n_drones, self.coverage.n_cols, self.coverage.n_rows),
            dtype=np.float64,
        )
        self.neighbors: list[np.ndarray] = [
            np.empty(0, dtype=np.int64) for _ in range(self.n_drones)
        ]
        self.tick_count = 0
        self.rng = np.random.default_rng()

        self.reset()

    # --- Episode lifecycle ------------------------------------------------

    def reset(self, seed: int | None = None) -> None:
        """Start a new episode, optionally reseeding the world."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        spawn = np.asarray(self.map.spawn_point, dtype=np.float64)
        self.positions = np.tile(spawn, (self.n_drones, 1))

        jitter = float(self.config.spawn_jitter)
        if jitter > 0.0:
            for i in range(self.n_drones):
                self.positions[i] = self._jittered_spawn(spawn, jitter)

        self.positions = np.clip(self.positions, self.map.low, self.map.high)
        self.velocities.fill(0.0)
        self.blocked.fill(False)
        self.tick_count = 0

        self.coverage.reset()
        self.belief.fill(0.0)
        self.neighbors = self._compute_neighbors()

        # The swarm sees the ground under it before the first decision.
        self._apply_sensing(record_reward=False)

    def _jittered_spawn(self, spawn: np.ndarray, jitter: float) -> np.ndarray:
        """Perturb the spawn point, retrying until the draw is outside a structure."""
        for _ in range(50):
            offset = self.rng.uniform(-jitter, jitter, size=3)
            candidate = np.clip(spawn + offset, self.map.low, self.map.high)
            if not self.map.is_blocked(candidate):
                return candidate
        return spawn.copy()

    # --- Simulation -------------------------------------------------------

    def step(self, actions: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        """Advance the world one tick.

        Args:
            actions: array of shape ``(n_drones, 3)`` with values in ``[-1, 1]``.
                Each row is a velocity command scaled by
                :attr:`SwarmConfig.step_scale`.

        Returns:
            ``(rewards, info)`` where ``rewards`` has one entry per drone and
            ``info`` holds the patrol metrics for this tick.
        """
        actions = np.asarray(actions, dtype=np.float64).reshape(self.n_drones, 3)
        actions = np.clip(actions, -1.0, 1.0)

        self._move(actions)
        self.coverage.age()
        if self.config.local_belief:
            self.belief += 1.0
            np.clip(self.belief, 0.0, self.config.max_idleness, out=self.belief)

        gains = self._apply_sensing(record_reward=True)

        self.neighbors = self._compute_neighbors()
        if self.config.share_coverage and self.config.local_belief:
            self._share_beliefs()

        self.tick_count += 1
        rewards = self._rewards(gains)
        return rewards, self.metrics()

    def _move(self, actions: np.ndarray) -> None:
        """Apply one displacement per drone, rejecting moves that collide."""
        deltas = actions * self.config.step_scale
        self.velocities = deltas

        for i in range(self.n_drones):
            current = self.positions[i]
            candidate = np.clip(current + deltas[i], self.map.low, self.map.high)

            if self.map.path_collides(current, candidate):
                self.blocked[i] = True
                self.velocities[i] = 0.0
                continue

            self.blocked[i] = False
            self.positions[i] = candidate

    def _apply_sensing(self, record_reward: bool) -> np.ndarray:
        """Refresh observed cells and return each drone's raw coverage gain.

        The gain is the total staleness cleared, in ticks. Cells seen by several
        drones on the same tick split the credit, so stacking the swarm on one
        spot pays no more than a single drone would.
        """
        sensor = self.config.sensor

        seen: list[tuple[np.ndarray, np.ndarray]] = []
        refreshers = np.zeros(
            (self.coverage.n_cols, self.coverage.n_rows), dtype=np.float64
        )

        for i in range(self.n_drones):
            cols, rows = self.coverage.visible_cells(self.positions[i], sensor)
            seen.append((cols, rows))
            if cols.size:
                np.add.at(refreshers, (cols, rows), 1.0)

        gains = np.zeros(self.n_drones, dtype=np.float64)
        if record_reward:
            for i, (cols, rows) in enumerate(seen):
                if cols.size == 0:
                    continue
                idleness = self.coverage.idleness[cols, rows]
                share = refreshers[cols, rows]
                gains[i] = float(np.sum(idleness / share))

        for i, (cols, rows) in enumerate(seen):
            self.coverage.observe(cols, rows)
            if self.config.local_belief and cols.size:
                self.belief[i, cols, rows] = 0.0

        return gains

    def _compute_neighbors(self) -> list[np.ndarray]:
        """Indices of the drones within ``detection_radius`` of each drone.

        Mirrors ``ProximityDetector.compute_neighbors/2``, in 3D.
        """
        if self.n_drones == 1:
            return [np.empty(0, dtype=np.int64)]

        diff = self.positions[:, None, :] - self.positions[None, :, :]
        distances = np.linalg.norm(diff, axis=-1)
        np.fill_diagonal(distances, np.inf)
        within = distances <= self.config.detection_radius
        return [np.nonzero(row)[0] for row in within]

    def _share_beliefs(self) -> None:
        """Merge idleness estimates between neighbours, freshest value winning.

        Merging is done from a snapshot so that, within a tick, information
        travels one hop only — a drone cannot relay what it just received.
        """
        snapshot = self.belief.copy()
        for i, neighbor_ids in enumerate(self.neighbors):
            if neighbor_ids.size == 0:
                continue
            incoming = snapshot[neighbor_ids].min(axis=0)
            np.minimum(self.belief[i], incoming, out=self.belief[i])

    def _rewards(self, gains: np.ndarray) -> np.ndarray:
        """Combine the reward terms into one scalar per drone.

        The coverage gain is divided by the size of a full sweep, so it reads as
        "average staleness cleared per unit of sweep" and lands near ``1`` per
        tick for a competent patrol. That is what makes the other weights
        meaningful: a collision costs half a good tick, not a hundred of them.
        """
        w = self.config.rewards
        rewards = w.coverage * (gains / self.cells_per_scan)

        if w.collision:
            rewards = rewards - w.collision * self.blocked.astype(np.float64)
        if w.step:
            rewards = rewards - w.step
        if w.altitude_energy:
            altitude = self.positions[:, 2] / max(self.map.ceiling, 1e-9)
            rewards = rewards - w.altitude_energy * altitude
        if w.global_idleness:
            mean_norm = self.coverage.mean_idleness() / self.config.max_idleness
            rewards = rewards - w.global_idleness * mean_norm

        return rewards

    # --- Introspection ----------------------------------------------------

    @property
    def truncated(self) -> bool:
        """Whether the episode has run its full length."""
        return self.tick_count >= self.config.max_ticks

    def metrics(self) -> dict[str, Any]:
        """Patrol metrics for the current tick."""
        return {
            "tick": self.tick_count,
            "mean_idleness": self.coverage.mean_idleness(),
            "max_idleness": self.coverage.max_idleness_now(),
            "coverage_fraction": self.coverage.coverage_fraction(),
            "blocked_moves": int(self.blocked.sum()),
            "mean_altitude": float(self.positions[:, 2].mean()),
            "mean_neighbors": float(
                np.mean([n.size for n in self.neighbors]) if self.n_drones else 0.0
            ),
        }

    def idleness_field(self, drone_index: int) -> np.ndarray:
        """Idleness field a drone should reason with, normalised to ``[0, 1]``.

        Returns the drone's own merged estimate under the default local-belief
        setting, or the true global field when ``local_belief`` is off.
        """
        if self.config.local_belief:
            return self.belief[drone_index] / self.config.max_idleness
        return self.coverage.normalized_idleness

    def snapshot(self) -> dict[str, Any]:
        """Full world state, for rendering and debugging."""
        return {
            "tick": self.tick_count,
            "map": self.map,
            "positions": self.positions.copy(),
            "velocities": self.velocities.copy(),
            "blocked": self.blocked.copy(),
            "idleness": self.coverage.normalized_idleness.copy(),
            "patrollable": self.coverage.patrollable.copy(),
            "neighbors": [n.copy() for n in self.neighbors],
        }
