"""The simulation itself: drones, movement, sensing, radio and reward.

Nothing in here knows about Gymnasium or Stable-Baselines3; ``env.py`` and
``vec_env.py`` wrap this class for the learning libraries.

What is kept from the Elixir simulator: positions are clamped to the map,
structures block movement, drones only talk to drones in range, and when two
reports disagree the newer one wins (``CommunicationRelay`` + ``KnowledgeStore``).

What changed, and can be switched back through ``SwarmConfig``:

* drones are spheres (``drone_radius``) and cannot touch each other;
* a move into a wall slides along it instead of being cancelled (``wall_sliding``);
* the radio relays tables hop by hop (``comm_radius``, ``communication``);
* roof heights are redrawn every episode (``random_building_heights``);
* people and vehicles walk on the ground, and the ones without a registered
  identifier are anomalies to find, follow and report (``anomalies``);
* one tick advances the whole swarm at once, instead of one timer per process.

The reward is described in ``RewardWeights``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from swarm_env.anomalies import AnomalyConfig, AnomalyTracker
from swarm_env.coverage import CoverageGrid, SensorSpec
from swarm_env.geometry import swept_min_distances
from swarm_env.maps import MapParams, get_map

#: Per-drone reward terms, before weighting. ``world.reward_terms`` holds the
#: latest value of each, which is what to inspect when tuning the weights.
REWARD_TERMS = (
    "exploration",
    "territory",
    "intrusion",
    "territory_patrol",
    "coverage",
    "collision",
    "drone_collision",
    "altitude",
    "global_idleness",
    "anomaly_detection",
    "anomaly_tracking",
    "anomaly_keep",
    "anomaly_release",
    "anomaly_report",
)


@dataclass(frozen=True)
class RewardWeights:
    """Weights of the reward terms (see ``SwarmWorld._score_sightings``).

    The camera terms are scaled so that 1.0 means "the best a drone can do in
    one tick", which keeps the weights comparable with each other.

    Attributes:
        exploration: seeing cells nobody in the swarm has seen yet. Large at the
            start, zero once the whole map is known.
        territory: seeing cells the drone owns.
        intrusion: penalty for seeing cells another drone owns. This is what
            splits the map into separate zones.
        territory_patrol: seeing own cells, weighted by how long they had gone
            unwatched. Hovering earns nothing here, so settled drones keep
            moving through their zone.
        coverage: the original reward (refresh stale cells anywhere on the map).
            Off by default, kept to compare against.
        collision: penalty when a move hits a structure.
        drone_collision: penalty when a move is stopped by another drone.
        step: constant penalty per tick.
        altitude_energy: penalty proportional to altitude.
        global_idleness: penalty proportional to the mean idleness of the whole
            map, shared by every drone.
        anomaly_detection: one-off bonus for the first sighting of an anomaly.
        anomaly_tracking: per tick, for each anomaly the drone keeps in view.
        anomaly_keep: per tick, once, for a drone that keeps at least one of its
            anomalies in view. With ``anomaly_tracking`` this pays for keeping
            as many in view as possible, and most for not losing the last one:
            when they split up, following one beats losing them all.
        anomaly_release: penalty each time a drone drops an anomaly it had
            lost for ``AnomalyConfig.release_after`` ticks.
        anomaly_report: one-off bonus for delivering a new anomaly to the base.
            Detection and report are split between the drones involved.
    """

    exploration: float = 1.0
    territory: float = 0.5
    intrusion: float = 0.5
    territory_patrol: float = 1.0
    coverage: float = 0.0
    collision: float = 0.5
    drone_collision: float = 1.0
    step: float = 0.0
    altitude_energy: float = 0.0
    global_idleness: float = 0.0
    anomaly_detection: float = 10.0
    anomaly_tracking: float = 1.0
    anomaly_keep: float = 1.0
    anomaly_release: float = 2.0
    anomaly_report: float = 5.0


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
        drone_radius: radius of each drone. 0 gives Elixir-style points.
        comm_radius: radio range. The Elixir simulator uses 50; 150 lets news
            cross a map in a few hops.
        cell_size: side of a ground coverage cell; the default matches the
            ``@cell_size`` of ``HeatmapWalk``.
        max_idleness: idleness cap in ticks. Also used to normalise the age of
            radio news in the observation.
        max_ticks: episode length; a patrol never terminates, it truncates.
        sensor: downward camera model shared by every drone.
        rewards: reward term weights.
        familiarity_decay: per-tick decay of each drone's familiarity with a
            cell. 0.995 is a half-life of about 140 ticks, so a zone is lost if
            it is not revisited.
        claim_threshold: familiarity needed to own a cell.
        random_building_heights: redraw every finite roof on each reset.
        building_height_range: range for those roofs. The default straddles the
            top of the camera band (120), so some roofs can be flown over while
            scanning and others cannot.
        spawn_spacing: distance between spawn slots, three radii by default.
            0 puts every drone on the spawn point (needs ``drone_radius=0``).
        spawn_jitter: random offset added to each spawn slot.
        wall_sliding: on a wall hit, keep the part of the move that is still
            free. Without it a stuck drone sees the same state every tick and a
            deterministic policy repeats the blocked move forever. The collision
            penalty applies either way.
        communication: turn the radio off entirely.
        local_belief: if False, every drone observes the true state of the
            world instead of what it knows. Only useful as an ablation.
        anomalies: ground traffic and intruder reporting; ``None`` turns it off.
    """

    map: str | MapParams = "city"
    n_drones: int = 4
    max_step: float = 5.0
    max_vertical_step: float | None = None
    drone_radius: float = 5.0
    comm_radius: float = 150.0
    cell_size: float = 20.0
    max_idleness: float = 200.0
    max_ticks: int = 1000
    sensor: SensorSpec = field(default_factory=SensorSpec)
    rewards: RewardWeights = field(default_factory=RewardWeights)
    familiarity_decay: float = 0.995
    claim_threshold: float = 0.5
    random_building_heights: bool = True
    building_height_range: tuple[float, float] = (30.0, 180.0)
    spawn_spacing: float | None = None
    spawn_jitter: float = 0.0
    wall_sliding: bool = True
    communication: bool = True
    local_belief: bool = True
    anomalies: AnomalyConfig | None = field(default_factory=AnomalyConfig)

    def __post_init__(self) -> None:
        low, high = (float(v) for v in self.building_height_range)
        object.__setattr__(self, "building_height_range", (low, high))

        if self.n_drones < 1:
            raise ValueError("n_drones must be >= 1")
        if self.max_step <= 0:
            raise ValueError("max_step must be positive")
        if self.max_ticks < 1:
            raise ValueError("max_ticks must be >= 1")
        if self.drone_radius < 0 or self.comm_radius < 0:
            raise ValueError("drone_radius and comm_radius must be >= 0")
        if not 0.0 < self.familiarity_decay < 1.0:
            raise ValueError("familiarity_decay must be in (0, 1)")
        if self.claim_threshold <= 0:
            raise ValueError("claim_threshold must be positive")
        if not 0.0 < low <= high:
            raise ValueError("building_height_range must satisfy 0 < low <= high")
        if self.formation_spacing < 2.0 * self.drone_radius and self.n_drones > 1:
            raise ValueError(
                "spawn_spacing must be at least two drone radii, "
                "or drones would spawn overlapping"
            )

    @property
    def vertical_step(self) -> float:
        return float(self.max_vertical_step if self.max_vertical_step is not None else self.max_step)

    @property
    def step_scale(self) -> np.ndarray:
        """Per-axis scaling from a normalised action to a displacement."""
        return np.array(
            [self.max_step, self.max_step, self.vertical_step], dtype=np.float64
        )

    @property
    def formation_spacing(self) -> float:
        """Distance between neighbouring spawn slots."""
        if self.spawn_spacing is not None:
            return float(self.spawn_spacing)
        return 3.0 * float(self.drone_radius)

    def with_(self, **changes: Any) -> "SwarmConfig":
        """Return a copy with the given fields replaced."""
        return replace(self, **changes)


class SwarmWorld:
    """``n_drones`` drones flying over one map.

    Main arrays (``n`` = number of drones, grids are ``(cols, rows)``):

    * ``positions``, ``velocities``: ``(n, 3)``. ``blocked`` / ``drone_blocked``
      flag moves stopped by a structure / by another drone.
    * ``familiarity``: ``(n, cols, rows)``, how much each drone has watched each
      cell lately. It decides who owns what (see ``owner_map``).
    * ``belief``, ``discovered``: what each drone thinks about idleness and about
      which cells the swarm has already seen.
    * ``known_positions``, ``known_age``, ``known_familiarity``: the radio table.
      Entry ``[i, j]`` is what drone ``i`` knows about drone ``j``.
    """

    def __init__(self, config: SwarmConfig | None = None) -> None:
        self.config = config or SwarmConfig()
        self.base_map: MapParams = get_map(self.config.map)
        self.map: MapParams = self.base_map
        self.coverage = CoverageGrid(
            self.base_map,
            cell_size=self.config.cell_size,
            max_idleness=self.config.max_idleness,
        )

        sensor = self.config.sensor
        self.cells_per_scan = self.coverage.cells_per_scan(sensor)
        # Unseen cells a drone uncovers per tick at full speed: the leading edge
        # of its footprint. Normalises the exploration term to ~1.
        self.frontier_cells = max(
            1.0,
            2.0 * sensor.best_radius * self.config.max_step / self.config.cell_size**2,
        )

        n = self.n_drones = self.config.n_drones
        grid = (self.coverage.n_cols, self.coverage.n_rows)

        self.positions = np.zeros((n, 3), dtype=np.float64)
        self.velocities = np.zeros((n, 3), dtype=np.float64)
        self.blocked = np.zeros(n, dtype=bool)
        self.drone_blocked = np.zeros(n, dtype=bool)

        self.familiarity = np.zeros((n, *grid), dtype=np.float64)
        self.belief = np.zeros((n, *grid), dtype=np.float64)
        self.discovered = np.zeros((n, *grid), dtype=bool)

        self.known_positions = np.zeros((n, n, 3), dtype=np.float64)
        self.known_age = np.full((n, n), np.inf, dtype=np.float64)
        self.known_familiarity = np.zeros((n, n, *grid), dtype=np.float64)

        self.anomalies: AnomalyTracker | None = None
        if self.config.anomalies is not None:
            self.anomalies = AnomalyTracker(self.config.anomalies, n, self.config.comm_radius)

        self.neighbors: list[np.ndarray] = [np.empty(0, dtype=np.int64) for _ in range(n)]
        self.reward_terms: dict[str, np.ndarray] = {}
        self.intrusion_rate = 0.0
        self.tick_count = 0
        self.rng = np.random.default_rng()

        self.reset()

    # --- Episode lifecycle ------------------------------------------------

    def reset(self, seed: int | None = None) -> None:
        """Start a new episode, optionally reseeding the world."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.map = self._episode_map()
        self.coverage.set_map(self.map)
        self.coverage.reset()

        self.positions = self._spawn_positions()
        self.velocities.fill(0.0)
        self.blocked.fill(False)
        self.drone_blocked.fill(False)
        self.tick_count = 0

        self.familiarity.fill(0.0)
        self.belief.fill(0.0)
        self.discovered.fill(False)
        self.known_positions.fill(0.0)
        self.known_age.fill(np.inf)
        self.known_familiarity.fill(0.0)
        self.reward_terms = {name: np.zeros(self.n_drones) for name in REWARD_TERMS}
        self.intrusion_rate = 0.0
        if self.anomalies is not None:
            self.anomalies.reset(self.map, self.rng, self.config.max_ticks)

        # Look down and exchange messages once before the first action.
        self._sense(record_reward=False)
        self._communicate()

    def _episode_map(self) -> MapParams:
        """The base map, with fresh random roofs when that is enabled."""
        if not self.config.random_building_heights or not self.base_map.structures:
            return self.base_map

        low, high = self.config.building_height_range
        heights = [
            min(float(self.rng.uniform(low, high)), self.base_map.ceiling)
            if math.isfinite(structure.height)
            else structure.height
            for structure in self.base_map.structures
        ]
        return self.base_map.with_heights(heights)

    def _spawn_positions(self) -> np.ndarray:
        """Formation around the spawn point: nearest free lattice slots first."""
        spawn = np.asarray(self.map.spawn_point, dtype=np.float64)
        spacing = self.config.formation_spacing

        if spacing <= 0.0:
            positions = np.tile(spawn, (self.n_drones, 1))
        else:
            positions = self._formation_slots(spawn, spacing)

        if self.config.spawn_jitter > 0.0:
            positions = self._jitter(positions)
        return positions

    def _formation_slots(self, spawn: np.ndarray, spacing: float) -> np.ndarray:
        """The ``n_drones`` open lattice points closest to ``spawn``."""
        for rings in range(1, 64):
            offsets = [
                (dx, dy)
                for dx in range(-rings, rings + 1)
                for dy in range(-rings, rings + 1)
            ]
            # Nearest first, then by angle, so the layout is deterministic.
            offsets.sort(key=lambda o: (o[0] ** 2 + o[1] ** 2, math.atan2(o[1], o[0])))

            slots = []
            for dx, dy in offsets:
                point = spawn + np.array([dx * spacing, dy * spacing, 0.0])
                inside = 0.0 <= point[0] <= self.map.width and 0.0 <= point[1] <= self.map.height
                if inside and not self.map.is_blocked(point):
                    slots.append(point)
                if len(slots) == self.n_drones:
                    return np.asarray(slots, dtype=np.float64)

        raise ValueError(
            f"cannot fit {self.n_drones} drones around the spawn point of "
            f"{self.map.name!r} with spacing {spacing}"
        )

    def _jitter(self, positions: np.ndarray) -> np.ndarray:
        """Perturb each slot while keeping it open and clear of the others."""
        jitter = float(self.config.spawn_jitter)
        clearance = 2.0 * self.config.drone_radius

        for i in range(self.n_drones):
            others = np.delete(positions, i, axis=0)
            for _ in range(50):
                candidate = np.clip(
                    positions[i] + self.rng.uniform(-jitter, jitter, size=3),
                    self.map.low,
                    self.map.high,
                )
                clear = others.size == 0 or np.min(
                    np.linalg.norm(others - candidate, axis=1)
                ) >= clearance
                if clear and not self.map.is_blocked(candidate):
                    positions[i] = candidate
                    break
        return positions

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
        if self.anomalies is not None:
            self.anomalies.step(self.tick_count + 1)
        self.coverage.age()
        if self.config.local_belief:
            self.belief += 1.0
            np.clip(self.belief, 0.0, self.config.max_idleness, out=self.belief)

        self._sense(record_reward=True)
        self._communicate()

        self.tick_count += 1
        return self._combine_rewards(), self.metrics()

    def _move(self, actions: np.ndarray) -> None:
        """Move every drone one tick, handling walls first and then each other.

        Drone contacts are resolved for the whole swarm at once: any moving
        drone whose path gets closer than two radii to another path is stopped,
        and the check repeats. Stopping a drone can't create a new overlap
        (start positions are always clear), so the loop terminates.
        """
        start = self.positions.copy()
        deltas = actions * self.config.step_scale
        target = np.clip(start + deltas, self.map.low, self.map.high)

        blocked = np.array(
            [self.map.path_collides(start[i], target[i]) for i in range(self.n_drones)],
            dtype=bool,
        )
        for i in np.nonzero(blocked)[0]:
            target[i] = self._slide(start[i], deltas[i]) if self.config.wall_sliding else start[i]

        drone_blocked = np.zeros(self.n_drones, dtype=bool)
        clearance = 2.0 * self.config.drone_radius
        if clearance > 0.0 and self.n_drones > 1:
            while True:
                gaps = swept_min_distances(start, target)
                moving = np.any(target != start, axis=1)
                stopped = (gaps < clearance - 1e-9).any(axis=1) & moving
                if not stopped.any():
                    break
                target[stopped] = start[stopped]
                drone_blocked |= stopped

        self.blocked = blocked
        self.drone_blocked = drone_blocked
        self.velocities = target - start
        self.positions = target

    # Axes of a blocked move to keep, tried in this order.
    _SLIDES = (
        (1.0, 0.0, 1.0),
        (0.0, 1.0, 1.0),
        (1.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
    )

    def _slide(self, start: np.ndarray, delta: np.ndarray) -> np.ndarray:
        """Longest collision-free version of a blocked move (or stay put)."""
        best = start
        best_length = 0.0
        for mask in self._SLIDES:
            candidate = np.clip(start + delta * mask, self.map.low, self.map.high)
            length = float(np.linalg.norm(candidate - start))
            if length > best_length + 1e-9 and not self.map.path_collides(start, candidate):
                best, best_length = candidate, length
        return best.copy()

    def _sense(self, record_reward: bool) -> None:
        """Every camera looks down; update the grid, familiarity and beliefs.

        Rewards are scored before the update, so "new" and "owned" refer to the
        state at the start of the tick.
        """
        grid = self.coverage
        sensor = self.config.sensor
        n = self.n_drones
        seen = [grid.visible_cells(self.positions[i], sensor) for i in range(n)]

        if record_reward:
            terms = self._score_sightings(seen)

        if self.anomalies is not None:
            radii = np.array([sensor.radius(float(z)) for z in self.positions[:, 2]])
            anomaly_terms = self.anomalies.sense(self.positions, radii, record_reward)
            if record_reward:
                terms.update(anomaly_terms)

        self.familiarity *= self.config.familiarity_decay
        for i, (cols, rows) in enumerate(seen):
            if cols.size == 0:
                continue
            grid.observe(cols, rows)
            self.familiarity[i, cols, rows] += 1.0
            if self.config.local_belief:
                self.belief[i, cols, rows] = 0.0
                self.discovered[i, cols, rows] = True

        if record_reward:
            self.reward_terms.update(terms)

    def _score_sightings(self, seen: list[tuple[np.ndarray, np.ndarray]]) -> dict[str, np.ndarray]:
        """Camera reward terms for each drone. New cells seen by several drones
        at once split the exploration credit between them."""
        grid = self.coverage
        n = self.n_drones
        owner = self.owner_map()
        unseen = grid.visit_count == 0

        watchers = np.zeros((grid.n_cols, grid.n_rows), dtype=np.float64)
        discoverers = np.zeros((grid.n_cols, grid.n_rows), dtype=np.float64)
        for cols, rows in seen:
            if cols.size:
                np.add.at(watchers, (cols, rows), 1.0)
                np.add.at(discoverers, (cols, rows), unseen[cols, rows].astype(np.float64))

        terms = {
            name: np.zeros(n)
            for name in ("exploration", "territory", "territory_patrol", "intrusion", "coverage")
        }
        intruded_total = 0
        seen_total = 0

        for i, (cols, rows) in enumerate(seen):
            if cols.size == 0:
                continue
            new = unseen[cols, rows]
            if new.any():
                terms["exploration"][i] = (
                    float(np.sum(1.0 / discoverers[cols[new], rows[new]])) / self.frontier_cells
                )

            cell_owner = owner[cols, rows]
            mine = cell_owner == i
            intruded = (cell_owner >= 0) & (cell_owner != i)
            terms["territory"][i] = float(np.count_nonzero(mine)) / self.cells_per_scan
            # The grid was aged before sensing, so a cell watched every tick reads
            # 1 here. Subtract it or hovering would earn patrol reward.
            stale_for = grid.idleness[cols[mine], rows[mine]] - 1.0
            terms["territory_patrol"][i] = (
                float(np.sum(np.maximum(stale_for, 0.0))) / self.cells_per_scan
            )
            terms["intrusion"][i] = float(np.count_nonzero(intruded)) / self.cells_per_scan
            terms["coverage"][i] = (
                float(np.sum(grid.idleness[cols, rows] / watchers[cols, rows])) / self.cells_per_scan
            )

            intruded_total += int(np.count_nonzero(intruded))
            seen_total += int(cols.size)

        self.intrusion_rate = intruded_total / seen_total if seen_total else 0.0
        return terms

    def _communicate(self) -> None:
        """One round of radio messages.

        Every entry ages one tick and each drone refreshes its own row. Drones in
        range then merge tables, keeping the freshest report about each drone
        (position and territory travel together), and merge their idleness and
        explored-cell maps. Merging reads a copy taken before the round, so news
        moves one hop per tick. Anomaly reports travel the same way and also go
        to the base station (see ``anomalies.py``).
        """
        n = self.n_drones
        me = np.arange(n)

        self.known_age += 1.0
        # Copies of other drones' familiarity decay at the same rate as the original.
        self.known_familiarity *= self.config.familiarity_decay
        self.known_age[me, me] = 0.0
        self.known_positions[me, me] = self.positions
        self.known_familiarity[me, me] = self.familiarity

        self.neighbors = self._compute_neighbors()
        if self.config.communication and n > 1:
            self._exchange_tables()
        if self.anomalies is not None:
            self.reward_terms["anomaly_report"] = self.anomalies.communicate(
                self.neighbors, self.positions, self.config.communication
            )

    def _exchange_tables(self) -> None:
        """Every drone merges what its neighbours knew at the start of the round."""
        me = np.arange(self.n_drones)
        age = self.known_age.copy()
        positions = self.known_positions.copy()
        familiarity = self.known_familiarity.copy()
        belief = self.belief.copy()
        discovered = self.discovered.copy()

        for i, neighbor_ids in enumerate(self.neighbors):
            if neighbor_ids.size == 0:
                continue

            reports = age[neighbor_ids]
            freshest = np.argmin(reports, axis=0)
            freshest_age = reports[freshest, me]
            newer = freshest_age < self.known_age[i]
            if newer.any():
                about = me[newer]
                source = neighbor_ids[freshest[newer]]
                self.known_age[i, about] = freshest_age[newer]
                self.known_positions[i, about] = positions[source, about]
                self.known_familiarity[i, about] = familiarity[source, about]

            if self.config.local_belief:
                np.minimum(self.belief[i], belief[neighbor_ids].min(axis=0), out=self.belief[i])
                self.discovered[i] |= discovered[neighbor_ids].any(axis=0)

    def _compute_neighbors(self) -> list[np.ndarray]:
        """Indices of the drones within radio range of each drone (3D)."""
        if self.n_drones == 1 or self.config.comm_radius <= 0.0:
            return [np.empty(0, dtype=np.int64) for _ in range(self.n_drones)]

        diff = self.positions[:, None, :] - self.positions[None, :, :]
        distances = np.linalg.norm(diff, axis=-1)
        np.fill_diagonal(distances, np.inf)
        within = distances <= self.config.comm_radius
        return [np.nonzero(row)[0] for row in within]

    def _combine_rewards(self) -> np.ndarray:
        """Weight the reward terms into one scalar per drone."""
        terms = self.reward_terms
        terms["collision"] = self.blocked.astype(np.float64)
        terms["drone_collision"] = self.drone_blocked.astype(np.float64)
        terms["altitude"] = self.positions[:, 2] / max(self.map.ceiling, 1e-9)
        terms["global_idleness"] = np.full(
            self.n_drones, self.coverage.mean_idleness() / self.config.max_idleness
        )

        w = self.config.rewards
        return (
            w.exploration * terms["exploration"]
            + w.territory * terms["territory"]
            - w.intrusion * terms["intrusion"]
            + w.territory_patrol * terms["territory_patrol"]
            + w.coverage * terms["coverage"]
            - w.collision * terms["collision"]
            - w.drone_collision * terms["drone_collision"]
            - w.step
            - w.altitude_energy * terms["altitude"]
            - w.global_idleness * terms["global_idleness"]
            + w.anomaly_detection * terms["anomaly_detection"]
            + w.anomaly_tracking * terms["anomaly_tracking"]
            + w.anomaly_keep * terms["anomaly_keep"]
            - w.anomaly_release * terms["anomaly_release"]
            + w.anomaly_report * terms["anomaly_report"]
        )

    # --- Territory --------------------------------------------------------

    def owner_map(self, familiarity: np.ndarray | None = None) -> np.ndarray:
        """Owner of every cell: the drone with the highest familiarity, if it
        reaches ``claim_threshold``, otherwise -1.

        Pass ``known_familiarity[i]`` to get drone ``i``'s point of view instead
        of the real one.
        """
        familiarity = self.familiarity if familiarity is None else familiarity
        strongest = familiarity.max(axis=0)
        owner = familiarity.argmax(axis=0)
        claimed = (strongest >= self.config.claim_threshold) & self.coverage.patrollable
        return np.where(claimed, owner, -1)

    # --- Introspection ----------------------------------------------------

    @property
    def truncated(self) -> bool:
        """Whether the episode has run its full length."""
        return self.tick_count >= self.config.max_ticks

    def metrics(self) -> dict[str, Any]:
        """Patrol metrics for the current tick."""
        grid = self.coverage
        owner = self.owner_map()
        claimed = float(np.count_nonzero(owner >= 0)) / max(grid.n_patrollable, 1)

        if self.n_drones > 1:
            diff = self.positions[:, None, :] - self.positions[None, :, :]
            distances = np.linalg.norm(diff, axis=-1)
            np.fill_diagonal(distances, np.inf)
            min_separation = float(distances.min())
        else:
            min_separation = float("inf")

        metrics = {
            "tick": self.tick_count,
            "mean_idleness": grid.mean_idleness(),
            "max_idleness": grid.max_idleness_now(),
            "coverage_fraction": grid.coverage_fraction(),
            "claimed_fraction": claimed,
            "intrusion_rate": self.intrusion_rate,
            "blocked_moves": int(self.blocked.sum()),
            "drone_collisions": int(self.drone_blocked.sum()),
            "mean_speed": float(np.linalg.norm(self.velocities, axis=1).mean()),
            "min_separation": min_separation,
            "mean_altitude": float(self.positions[:, 2].mean()),
            "mean_neighbors": float(np.mean([n.size for n in self.neighbors])),
        }
        if self.anomalies is not None:
            metrics.update(self.anomalies.metrics())
        return metrics

    # --- What each drone knows (read by observations.py) --------------------

    def idleness_field(self, drone_index: int) -> np.ndarray:
        """Idleness the drone believes in, normalised to ``[0, 1]``."""
        if self.config.local_belief:
            return self.belief[drone_index] / self.config.max_idleness
        return self.coverage.normalized_idleness

    def discovered_field(self, drone_index: int) -> np.ndarray:
        """Cells the drone believes the swarm has already seen."""
        if self.config.local_belief:
            return self.discovered[drone_index]
        return self.coverage.visit_count > 0

    def territory_fields(self, drone_index: int) -> tuple[np.ndarray, np.ndarray]:
        """``(mine, theirs)``: cells the drone believes it owns / others own."""
        familiarity = (
            self.known_familiarity[drone_index] if self.config.local_belief else self.familiarity
        )
        owner = self.owner_map(familiarity)
        return owner == drone_index, (owner >= 0) & (owner != drone_index)

    def known_drones(self, drone_index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(ids, positions, ages)`` of every other drone the drone has news of."""
        if self.config.local_belief:
            positions = self.known_positions[drone_index]
            ages = self.known_age[drone_index]
        else:
            positions = self.positions
            ages = np.zeros(self.n_drones)

        others = (np.arange(self.n_drones) != drone_index) & np.isfinite(ages)
        return np.nonzero(others)[0], positions[others], ages[others]

    def known_anomalies(self, drone_index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(positions, ages, responsible)`` of the anomalies the drone knows about.

        Positions are on the ground, ``(k, 2)``. ``responsible`` says whether
        following that anomaly is this drone's job: it is the anomaly's tracker,
        or nobody is tracking it and no other drone in the drone's radio table
        is nearer to it.
        """
        tracker = self.anomalies
        if tracker is None:
            return np.empty((0, 2)), np.empty(0), np.empty(0, dtype=bool)

        if self.config.local_belief:
            ids, positions, ages = tracker.known(drone_index)
        else:
            ids = np.nonzero(tracker.active & tracker.anomalous)[0]
            positions, ages = tracker.positions[ids], np.zeros(ids.size)

        mine = np.linalg.norm(positions - self.positions[drone_index, :2], axis=1)
        _, others, _ = self.known_drones(drone_index)
        if others.size == 0 or positions.size == 0:
            closest = np.ones(len(positions), dtype=bool)
        else:
            theirs = np.linalg.norm(positions[:, None, :] - others[None, :, :2], axis=-1)
            closest = mine <= theirs.min(axis=1)

        if not tracker.config.handoff:
            return positions, ages, closest
        assigned = tracker.tracker[ids]
        return positions, ages, np.where(assigned >= 0, assigned == drone_index, closest)

    def pending_report(self, drone_index: int) -> bool:
        """Whether the drone holds anomaly news the base has not acknowledged."""
        tracker = self.anomalies
        if tracker is None:
            return False
        if self.config.local_belief:
            return tracker.pending(drone_index)
        unreported = tracker.active & (tracker.first_seen >= 0) & (tracker.reported_at < 0)
        return bool(unreported.any())
