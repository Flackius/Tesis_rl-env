"""The 3D swarm world: drones, movement, communication and the patrol reward.

This is the simulation proper — no Gymnasium, no Stable-Baselines3. The RL
wrappers in :mod:`swarm_env.env` and :mod:`swarm_env.vec_env` only translate
between this world and the learning libraries.

Semantics kept from the Elixir Swarm Simulator:

* a move is rejected outright when it would collide — the drone stays where it
  is, exactly like ``RandomWalk`` exhausting its attempts;
* positions are clamped to the map bounds rather than wrapped;
* drones only exchange information with drones in range, the role of
  ``CommunicationRelay``, and merging keeps the fresher value, the rule of
  ``KnowledgeStore``.

Deliberate extensions over the Elixir point agents:

* **Drones are spheres** of radius ``drone_radius``. Two drones may not come
  closer than two radii at any moment of a tick, so moves are checked along
  their whole path, not only at the end point. Because of this the swarm can no
  longer spawn stacked on one point; it starts in a tight formation around the
  map's spawn point. Walls still collide with the drone's centre, as in Elixir.
* **Communication is a gossip protocol.** Every drone keeps a table with the
  last known position and territory of every other drone, plus the age of that
  information. Drones within ``comm_radius`` swap tables each tick, keeping the
  fresher entry, so news travels hop by hop across the swarm and a drone knows
  roughly where everyone is even out of direct range.
* **Roof heights are drawn at random** on every reset (``building_height_range``),
  so a policy cannot memorise one skyline. Infinite walls stay infinite.
* **The reward is territorial.** Discovering ground nobody has seen pays, which
  drives an initial exploration of the whole map. After that, the pay comes from
  re-observing ground a drone already *owns* — ground it has watched more than
  anyone else lately — while watching another drone's ground is penalised. The
  expected behaviour is explore first, then settle: each drone keeps to its own
  sub-zone and the swarm partitions the map.
* One ``tick`` advances everything synchronously, where the Elixir version runs
  every process on its own 30 ms timer; that is what makes the environment
  reproducible for RL.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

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
)


@dataclass(frozen=True)
class RewardWeights:
    """Weights of the reward terms.

    Every sensing term is normalised so that ``1`` means "one tick doing this as
    well as a drone possibly can", which keeps the weights comparable.

    Attributes:
        exploration: pay for observing ground nobody in the swarm has seen yet;
            ``1`` is a drone sweeping unseen ground at full speed. It drives the
            first phase and fades away once the map is known.
        territory: pay for re-observing ground the drone owns; ``1`` is its
            whole camera footprint on its own ground. This is what rewards
            "visiting what is already visited" and makes drones settle.
        intrusion: penalty for observing ground another drone owns; ``1`` is the
            whole footprint on someone else's ground. It is what splits the map
            into separate sub-zones instead of letting drones pile up.
        territory_patrol: pay for refreshing the drone's own ground, in
            proportion to how long each cell had gone unobserved. A drone that
            hovers earns nothing from it — what it sees never goes stale — while
            one that sweeps its sub-zone earns more the larger the zone it keeps.
            This is what keeps settled drones moving through their zone, and
            growing it into ground nobody watches, instead of freezing.
        coverage: the previous, whole-map patrol reward — pay for refreshing
            stale ground wherever it is. Off by default; kept for comparison.
        collision: penalty on a tick whose move was stopped by a structure.
        drone_collision: penalty on a tick whose move was stopped by another
            drone.
        step: constant per-tick penalty.
        altitude_energy: penalty proportional to normalised altitude.
        global_idleness: penalty proportional to the swarm-wide mean normalised
            idleness, shared by every drone.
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
        drone_radius: radius of each drone's sphere. ``0`` turns drones back
            into Elixir-style points that can overlap.
        comm_radius: range of the radio. Drones closer than this exchange their
            tables every tick. The Elixir simulator uses ``50``
            (``:detection_radius``); the larger default here lets news cross a
            map in a few hops.
        cell_size: side of a ground coverage cell; the default matches the
            ``@cell_size`` of ``HeatmapWalk``.
        max_idleness: idleness cap, in ticks; also the age at which an entry of
            the communication table counts as fully stale.
        max_ticks: episode length; a patrol never terminates, it truncates.
        sensor: downward camera model shared by every drone.
        rewards: reward term weights.
        familiarity_decay: per-tick decay of how familiar a drone is with each
            cell. Ownership fades where a drone stops looking, so territories
            can move. ``0.995`` is a half-life of about 140 ticks.
        claim_threshold: familiarity needed to own a cell.
        random_building_heights: draw every finite roof at random on reset.
        building_height_range: ``(low, high)`` range for those roofs. The
            default straddles the top of the scanning band (120): some roofs
            can be overflown while scanning, others cannot.
        spawn_spacing: distance between neighbouring slots of the spawn
            formation; defaults to three drone radii. ``0`` spawns every drone
            on the spawn point, as Elixir does, and needs ``drone_radius=0``.
        spawn_jitter: radius of a uniform perturbation added to each slot.
        wall_sliding: when a move would hit a structure, keep the part of it
            that is still possible — slide along the wall, or only climb —
            instead of cancelling the whole move. Without it a drone pushing
            into a wall sees the same state tick after tick, and a
            deterministic policy repeats the same blocked move forever.
            ``False`` restores the Elixir rule of rejecting the move outright.
            The collision penalty applies either way.
        communication: whether drones exchange anything at all. Without it a
            drone only knows its own position and what its own camera saw.
        local_belief: when ``True`` (default) each drone observes only what it
            knows; when ``False`` it reads the true state of the whole world —
            an ablation that breaks the simulator's local-information rule.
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
    """A patrol scenario: ``n_drones`` flying over one map, tick by tick.

    State worth knowing about when reading or testing the world:

    * ``positions``, ``velocities`` — ``(n, 3)``; ``blocked`` and
      ``drone_blocked`` flag moves stopped by a structure or by another drone.
    * ``familiarity`` — ``(n, cols, rows)``, the ground truth of how much each
      drone has watched each cell lately. The owner of a cell is the drone with
      the highest familiarity above ``claim_threshold``.
    * ``belief``, ``discovered`` — ``(n, cols, rows)``, what each drone believes
      about idleness and about which cells the swarm has already seen.
    * ``known_positions``, ``known_age``, ``known_familiarity`` — drone ``i``'s
      communication table: where it believes drone ``j`` is, how old that news
      is, and its copy of ``j``'s familiarity. Row ``i`` of drone ``i`` is exact.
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

        # Before the first decision the swarm looks at the ground below it and
        # exchanges a first round of messages.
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
        self.coverage.age()
        if self.config.local_belief:
            self.belief += 1.0
            np.clip(self.belief, 0.0, self.config.max_idleness, out=self.belief)

        self._sense(record_reward=True)
        self._communicate()

        self.tick_count += 1
        return self._combine_rewards(), self.metrics()

    def _move(self, actions: np.ndarray) -> None:
        """Apply one displacement per drone, rejecting moves that collide.

        Structures are checked first, per drone; with ``wall_sliding`` a move
        that hits one keeps whatever part of it is still possible (see
        :meth:`_slide`), and ``blocked`` still flags it. Drone-to-drone contact is then
        resolved for the whole swarm at once: any moving drone whose path comes
        closer than two radii to another drone's path is stopped, and the check
        repeats until no conflict is left. Stopping a drone never creates a new
        overlap, because every drone's position at the start of the tick is
        clear of the others, so the loop always ends — at worst with everyone
        in place.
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

    # Components of a blocked move to try keeping, in order of preference.
    _SLIDES = (
        (1.0, 0.0, 1.0),  # along y's wall: keep x and altitude
        (0.0, 1.0, 1.0),  # along x's wall: keep y and altitude
        (1.0, 1.0, 0.0),  # keep the horizontal move, drop the climb or dive
        (0.0, 0.0, 1.0),  # only climb or descend
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
    )

    def _slide(self, start: np.ndarray, delta: np.ndarray) -> np.ndarray:
        """Longest collision-free part of a blocked move, or ``start``.

        Candidates drop one or two axes of the move; the one that still moves
        the drone farthest wins, ties going to the order in ``_SLIDES``.
        """
        best = start
        best_length = 0.0
        for mask in self._SLIDES:
            candidate = np.clip(start + delta * mask, self.map.low, self.map.high)
            length = float(np.linalg.norm(candidate - start))
            if length > best_length + 1e-9 and not self.map.path_collides(start, candidate):
                best, best_length = candidate, length
        return best.copy()

    def _sense(self, record_reward: bool) -> None:
        """Let every camera look down, and score what it saw.

        Scores are computed against the state *before* this tick's sightings:
        a cell is "new" if nobody had seen it, and "owned" by whoever owned it
        at the start of the tick. Cells discovered by several drones at once
        split the exploration credit.
        """
        grid = self.coverage
        sensor = self.config.sensor
        n = self.n_drones
        seen = [grid.visible_cells(self.positions[i], sensor) for i in range(n)]

        if record_reward:
            terms = self._score_sightings(seen)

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
            # Idleness has just been aged by one tick, so a cell watched without
            # a break reads 1. Only staleness beyond that counts; otherwise a
            # hovering drone would be paid for "refreshing" what it never left.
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
        """One round of the gossip protocol.

        Each drone refreshes its own entry, every other entry ages by a tick,
        and drones in radio range merge tables: for every drone ``j`` they keep
        whichever report about ``j`` is freshest, carrying its position and its
        territory together, and they merge their maps of idleness and of
        explored ground. Merging reads a snapshot, so within one tick news moves
        a single hop — the same rule the Elixir relay follows.
        """
        n = self.n_drones
        me = np.arange(n)

        self.known_age += 1.0
        # Copies of other drones' territory fade exactly like the real thing.
        self.known_familiarity *= self.config.familiarity_decay
        self.known_age[me, me] = 0.0
        self.known_positions[me, me] = self.positions
        self.known_familiarity[me, me] = self.familiarity

        self.neighbors = self._compute_neighbors()
        if not self.config.communication or n == 1:
            return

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
        )

    # --- Territory --------------------------------------------------------

    def owner_map(self, familiarity: np.ndarray | None = None) -> np.ndarray:
        """Owner of every cell (drone index, or ``-1`` for nobody).

        A cell belongs to the drone that has watched it most lately, provided
        that familiarity reaches ``claim_threshold``. Defaults to the ground
        truth; pass a drone's ``known_familiarity`` to get its point of view.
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

        return {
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

    # --- What a drone knows (observations read these) ----------------------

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

    def snapshot(self) -> dict[str, Any]:
        """Full world state, for rendering and debugging."""
        return {
            "tick": self.tick_count,
            "map": self.map,
            "positions": self.positions.copy(),
            "velocities": self.velocities.copy(),
            "blocked": self.blocked.copy(),
            "drone_blocked": self.drone_blocked.copy(),
            "idleness": self.coverage.normalized_idleness.copy(),
            "patrollable": self.coverage.patrollable.copy(),
            "owner": self.owner_map(),
            "neighbors": [n.copy() for n in self.neighbors],
        }
