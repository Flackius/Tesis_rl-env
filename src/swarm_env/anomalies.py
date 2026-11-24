"""People and vehicles on the ground, and how the swarm finds and reports intruders.

Walkers move on open ground. Authorized ones (workers, farm vehicles) carry an
identifier from a registry that every drone and the base station know. A
walker whose identifier is missing, or not in the registry, is an anomaly.

When a drone's camera covers a walker it reads the identifier and classifies
it. Anomalies go into the drone's report table (last position seen, age of the
news), which travels over the radio like the drone table does. The base
station sits at the map's spawn point; when a report reaches it the anomaly
counts as reported, and the acknowledgement travels back the same way, so each
drone knows whether its news still has to be delivered.

Each anomaly has one tracker, the drone whose job is to follow it: the first
drone to see it. When another drone comes so close that its camera also covers
the anomaly, and keeps it covered for a few ticks, the tracker hands the job
over and can go back to its own zone. Only a drone that comes into view after
the tracker took the job can take it (drones that were already watching
together do not pass it around), a drone only passing by does not keep it in
view long enough to take it, and the drone that handed it over cannot take it
back for a while.

Not in the Elixir simulator. ``SwarmConfig(anomalies=None)`` turns all of this
off and leaves the observation as it was before.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from swarm_env.maps import MapParams

#: Identifier of a walker that carries none.
NO_TAG = -1


@dataclass(frozen=True)
class AnomalyConfig:
    """Ground traffic and reporting.

    Attributes:
        n_authorized: walkers with a registered identifier. They stay the
            whole episode.
        n_intruders: walkers without one. Each arrives at a random tick and
            leaves after ``intruder_lifetime`` ticks.
        unknown_tag_share: share of intruders that carry an identifier which
            is not in the registry; the rest carry none. Both are anomalies.
        walk_speed: ground distance per tick (drones fly up to 5).
        intruder_lifetime: ``(min, max)`` ticks an intruder stays on the map.
        arrival_window: intruders arrive during this share of the episode.
        base_range: radio range of the base station; ``None`` uses
            ``SwarmConfig.comm_radius``.
        memory: a drone forgets an anomaly it has had no news about for this
            many ticks.
        handoff: one tracker per anomaly, handed to another drone that comes
            close enough to have it in view too. Off: every drone watching an
            anomaly shares the tracking reward.
        release_after: a tracker that has not seen its anomaly for this many
            ticks drops it, and the next drone to see it takes over.
        handoff_cooldown: ticks after a handoff before the next one.
        handback_after: ticks before a drone can take back an anomaly it
            handed over, so two drones over the same anomaly do not pass it
            back and forth.
        handoff_confirm: ticks a drone must keep the anomaly in view before it
            takes the job; until then the tracker keeps it. Stops a drone that
            only crosses the edge of the anomaly with its camera from taking a
            job it is not going to do. 0 hands over on the first tick in view
            (runs saved before this existed load that way).
    """

    n_authorized: int = 3
    n_intruders: int = 3
    unknown_tag_share: float = 0.5
    walk_speed: float = 1.5
    intruder_lifetime: tuple[float, float] = (150.0, 350.0)
    arrival_window: float = 0.75
    base_range: float | None = None
    memory: float = 100.0
    handoff: bool = True
    release_after: float = 60.0
    handoff_cooldown: int = 10
    handback_after: int = 60
    handoff_confirm: int = 10

    def __post_init__(self) -> None:
        low, high = (float(v) for v in self.intruder_lifetime)
        object.__setattr__(self, "intruder_lifetime", (low, high))

        if self.n_authorized < 0 or self.n_intruders < 0:
            raise ValueError("n_authorized and n_intruders must be >= 0")
        if not 0.0 <= self.unknown_tag_share <= 1.0:
            raise ValueError("unknown_tag_share must be in [0, 1]")
        if self.walk_speed < 0:
            raise ValueError("walk_speed must be >= 0")
        if not 1.0 <= low <= high:
            raise ValueError("intruder_lifetime must satisfy 1 <= min <= max")
        if not 0.0 < self.arrival_window <= 1.0:
            raise ValueError("arrival_window must be in (0, 1]")
        if self.base_range is not None and self.base_range < 0:
            raise ValueError("base_range must be >= 0")
        if self.memory <= 0:
            raise ValueError("memory must be positive")
        if self.release_after <= 0 or self.handoff_cooldown < 0:
            raise ValueError("release_after must be positive and handoff_cooldown >= 0")
        if self.handback_after < 0 or self.handoff_confirm < 0:
            raise ValueError("handback_after and handoff_confirm must be >= 0")


class AnomalyTracker:
    """Walkers, plus what each drone and the base station know about them.

    Walker ``k`` is an intruder for ``k < n_intruders`` and authorized after
    that. Arrays over walkers have length ``m``; report tables are ``(n, m)``
    with entry ``[i, k]`` being what drone ``i`` knows about walker ``k``.
    Only anomalies ever enter the report tables.

    Args:
        config: traffic and reporting parameters.
        n_drones: swarm size.
        comm_radius: drone radio range, used when ``config.base_range`` is None.
    """

    def __init__(self, config: AnomalyConfig, n_drones: int, comm_radius: float) -> None:
        self.config = config
        self.n_drones = n_drones
        self.base_range = float(config.base_range if config.base_range is not None else comm_radius)

        m = self.n_walkers = config.n_intruders + config.n_authorized
        self.positions = np.zeros((m, 2), dtype=np.float64)
        self.targets = np.zeros((m, 2), dtype=np.float64)
        self.active = np.zeros(m, dtype=bool)
        self.tags = np.full(m, NO_TAG, dtype=np.int64)
        self.registry: frozenset[int] = frozenset()
        self.anomalous = np.zeros(m, dtype=bool)
        self.arrival = np.zeros(m, dtype=np.int64)
        self.departure = np.zeros(m, dtype=np.int64)

        self.first_seen = np.full(m, -1, dtype=np.int64)
        self.reported_at = np.full(m, -1, dtype=np.int64)
        self.identified = np.zeros(m, dtype=bool)
        self.seen = np.zeros((n_drones, m), dtype=bool)
        self.active_ticks = np.zeros(m, dtype=np.int64)
        self.watched_ticks = np.zeros(m, dtype=np.int64)

        self.tracker = np.full(m, -1, dtype=np.int64)
        self.last_tracked = np.zeros(m, dtype=np.int64)
        self.last_handoff = np.full(m, -(10**9), dtype=np.int64)
        self.previous = np.full(m, -1, dtype=np.int64)
        self.view_since = np.full((n_drones, m), -1, dtype=np.int64)
        self.handoffs = 0
        #: ``(tick, anomaly, giver, receiver)`` of every handoff this episode.
        self.handoff_log: list[tuple[int, int, int, int]] = []
        #: Times a tracker lost an anomaly for ``release_after`` ticks and dropped it.
        self.releases = 0
        self.released = np.zeros(n_drones)

        self.known_xy = np.zeros((n_drones, m, 2), dtype=np.float64)
        self.known_age = np.full((n_drones, m), np.inf, dtype=np.float64)
        self.acked = np.zeros((n_drones, m), dtype=bool)
        self.base_xy = np.zeros((m, 2), dtype=np.float64)
        self.base_age = np.full(m, np.inf, dtype=np.float64)

        self.base_position = np.zeros(3, dtype=np.float64)
        self.map: MapParams | None = None
        self.rng = np.random.default_rng()
        self.tick = 0

    # --- Episode lifecycle ------------------------------------------------

    def reset(self, map_params: MapParams, rng: np.random.Generator, max_ticks: int) -> None:
        """Draw this episode's walkers, identifiers and intruder schedule."""
        config = self.config
        self.map = map_params
        self.rng = rng
        self.tick = 0
        self.base_position = np.asarray(map_params.spawn_point, dtype=np.float64)

        n_intruders = config.n_intruders
        authorized_tags = np.arange(100, 100 + config.n_authorized, dtype=np.int64)
        self.registry = frozenset(int(tag) for tag in authorized_tags)

        # Intruders either carry nothing or an identifier the registry lacks.
        unknown = rng.random(n_intruders) < config.unknown_tag_share
        foreign = rng.integers(900, 1000, size=n_intruders)
        self.tags[:n_intruders] = np.where(unknown, foreign, NO_TAG)
        self.tags[n_intruders:] = authorized_tags
        self.anomalous = np.array([int(tag) not in self.registry for tag in self.tags], dtype=bool)

        latest = max(1, int(config.arrival_window * max_ticks))
        low, high = config.intruder_lifetime
        self.arrival[:n_intruders] = rng.integers(1, latest + 1, size=n_intruders)
        lifetimes = rng.uniform(low, high, size=n_intruders).astype(np.int64)
        self.departure[:n_intruders] = self.arrival[:n_intruders] + lifetimes
        self.arrival[n_intruders:] = 0
        self.departure[n_intruders:] = np.iinfo(np.int64).max

        self.active.fill(False)
        for k in range(n_intruders, self.n_walkers):
            self._place(k, self._open_point())

        self.first_seen.fill(-1)
        self.reported_at.fill(-1)
        self.identified.fill(False)
        self.seen.fill(False)
        self.active_ticks.fill(0)
        self.watched_ticks.fill(0)
        self.tracker.fill(-1)
        self.last_tracked.fill(0)
        self.last_handoff.fill(-(10**9))
        self.previous.fill(-1)
        self.view_since.fill(-1)
        self.handoffs = 0
        self.handoff_log = []
        self.releases = 0
        self.released.fill(0.0)
        self.known_xy.fill(0.0)
        self.known_age.fill(np.inf)
        self.acked.fill(False)
        self.base_xy.fill(0.0)
        self.base_age.fill(np.inf)

    # --- Simulation -------------------------------------------------------

    def step(self, tick: int) -> None:
        """Intruders come and go, everyone on the ground walks, news ages."""
        self.tick = tick
        for k in range(self.config.n_intruders):
            if not self.active[k] and self.arrival[k] == tick:
                self._place(k, self._edge_point())
            elif self.active[k] and tick >= self.departure[k]:
                self.active[k] = False

        for k in np.nonzero(self.active)[0]:
            self._walk(int(k))

        self.known_age += 1.0
        self.base_age += 1.0

    def sense(
        self,
        drone_positions: np.ndarray,
        radii: np.ndarray,
        record: bool,
    ) -> dict[str, np.ndarray]:
        """Cameras look at the walkers under them and classify what they see.

        ``radii`` is each drone's camera radius on the ground (0 outside the
        scanning band). Returns the ``anomaly_detection`` term,
        split between the drones that see an anomaly first, and the
        ``anomaly_tracking`` term, which goes to each anomaly's tracker while it
        has the anomaly in view (or, with ``handoff`` off, is split between
        everyone watching it). Also ``anomaly_keep``, 1 for a drone that has at
        least one of its anomalies in view, so that losing the last one costs
        more than losing one of several, and ``anomaly_release``, the anomalies
        the drone dropped this tick after losing them for ``release_after``.
        """
        offsets = self.positions[None, :, :] - drone_positions[:, None, :2]
        distances = np.linalg.norm(offsets, axis=-1)
        self.seen = self.active[None, :] & (distances <= radii[:, None]) & (radii[:, None] > 0.0)

        self.identified |= (self.seen & ~self.anomalous[None, :]).any(axis=0)
        watched = self.seen & self.anomalous[None, :]
        rows, cols = np.nonzero(watched)
        self.known_xy[rows, cols] = self.positions[cols]
        self.known_age[rows, cols] = 0.0

        watchers = watched.sum(axis=0)
        share = np.divide(1.0, watchers, out=np.zeros(self.n_walkers), where=watchers > 0)
        if self.config.handoff:
            self._assign(drone_positions, watched)
            tracking = np.zeros(self.n_drones)
            for k in np.nonzero(self.tracker >= 0)[0]:
                tracking[self.tracker[k]] += float(watched[self.tracker[k], k])
            keeping = (tracking > 0.0).astype(np.float64)
        else:
            tracking = (watched * share).sum(axis=1)
            keeping = watched.any(axis=1).astype(np.float64)
        terms = {
            "anomaly_tracking": tracking,
            "anomaly_keep": keeping,
            "anomaly_release": self.released.copy(),
            "anomaly_detection": np.zeros(self.n_drones),
        }
        if not record:
            return terms

        new = (self.first_seen < 0) & (watchers > 0)
        terms["anomaly_detection"] = (watched[:, new] * share[new]).sum(axis=1)
        self.first_seen[new] = self.tick

        present = self.active & self.anomalous
        self.active_ticks += present
        self.watched_ticks += present & (watchers > 0)
        return terms

    def _assign(self, drone_positions: np.ndarray, watched: np.ndarray) -> None:
        """Keep one tracker per anomaly, and hand it over to drones that come close."""
        config = self.config
        tick = self.tick
        present = self.active & self.anomalous
        self.tracker[~present] = -1
        ground = drone_positions[:, :2]
        # Tick since which each drone has had each anomaly in view (-1: not now).
        self.view_since[~watched] = -1
        self.view_since[watched & (self.view_since < 0)] = tick
        self.released.fill(0.0)

        for k in np.nonzero(present)[0]:
            tracker = int(self.tracker[k])
            if tracker >= 0 and watched[tracker, k]:
                self.last_tracked[k] = tick
            elif tracker >= 0 and tick - self.last_tracked[k] > config.release_after:
                self.released[tracker] += 1.0
                self.releases += 1
                self.tracker[k] = tracker = -1

            if tracker < 0:
                watchers = np.nonzero(watched[:, k])[0]
                if watchers.size == 0:
                    continue
                distances = np.linalg.norm(ground[watchers] - self.positions[k], axis=1)
                tracker = int(watchers[np.argmin(distances)])
                self.tracker[k] = tracker
                self.last_tracked[k] = tick
                # Taking the job starts the cooldown too.
                self.last_handoff[k] = tick
                self.previous[k] = -1

            if tick - self.last_handoff[k] < config.handoff_cooldown:
                continue
            # A drone that came close enough to have the anomaly in view after
            # the tracker took the job, and has kept it in view for
            # ``handoff_confirm`` ticks, takes over, the nearest one if several
            # do. Drones already watching when the job was taken don't count,
            # or drones flying together would pass it around; the drone that
            # just handed it over is left out for a while too.
            since = self.view_since[:, k]
            takers = (
                watched[:, k]
                & (since > self.last_handoff[k])
                & (tick - since >= config.handoff_confirm)
            )
            takers[tracker] = False
            if self.previous[k] >= 0 and tick - self.last_handoff[k] < config.handback_after:
                takers[self.previous[k]] = False
            if not takers.any():
                continue
            reach = np.linalg.norm(ground - self.positions[k], axis=1)
            new = int(np.argmin(np.where(takers, reach, np.inf)))
            self.acked[new, k] |= self.acked[tracker, k]
            self.previous[k] = tracker
            self.tracker[k] = new
            self.last_handoff[k] = tick
            self.last_tracked[k] = tick
            self.handoffs += 1
            self.handoff_log.append((tick, int(k), tracker, new))

    def communicate(
        self, neighbors: list[np.ndarray], drone_positions: np.ndarray, radio_on: bool
    ) -> np.ndarray:
        """Merge report tables between drones in range, then talk to the base.

        Like the drone table, the freshest report about each anomaly wins and
        news moves one hop per tick. Drones in range of the base hand it their
        reports and get its acknowledgements back. Returns the
        ``anomaly_report`` term: one point per anomaly the base hears about for
        the first time, split between the drones that delivered it.
        """
        delivered = np.zeros(self.n_drones)
        if not radio_on:
            return delivered

        age = self.known_age.copy()
        xy = self.known_xy.copy()
        acked = self.acked.copy()
        walkers = np.arange(self.n_walkers)

        for i, neighbor_ids in enumerate(neighbors):
            if neighbor_ids.size == 0:
                continue
            reports = age[neighbor_ids]
            freshest = np.argmin(reports, axis=0)
            freshest_age = reports[freshest, walkers]
            newer = freshest_age < self.known_age[i]
            if newer.any():
                self.known_age[i, newer] = freshest_age[newer]
                self.known_xy[i, newer] = xy[neighbor_ids[freshest[newer]], walkers[newer]]
            self.acked[i] |= acked[neighbor_ids].any(axis=0)

        in_range = np.linalg.norm(drone_positions - self.base_position, axis=1) <= self.base_range
        if not in_range.any():
            return delivered

        senders = np.nonzero(in_range)[0]
        reports = age[senders]
        freshest = np.argmin(reports, axis=0)
        freshest_age = reports[freshest, walkers]
        newer = freshest_age < self.base_age
        first_time = newer & ~np.isfinite(self.base_age)
        self.base_age[newer] = freshest_age[newer]
        self.base_xy[newer] = xy[senders[freshest[newer]], walkers[newer]]

        if first_time.any():
            self.reported_at[first_time] = self.tick
            holders = np.isfinite(reports[:, first_time])
            delivered[senders] = (holders / holders.sum(axis=0)).sum(axis=1)

        self.acked[senders] |= np.isfinite(self.base_age)[None, :]
        return delivered

    # --- What a drone knows ------------------------------------------------

    def known(self, drone_index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(ids, positions, ages)`` of the anomalies the drone remembers."""
        ages = self.known_age[drone_index]
        remembered = ages <= self.config.memory
        ids = np.nonzero(remembered)[0]
        return ids, self.known_xy[drone_index, ids], ages[ids]

    def pending(self, drone_index: int) -> bool:
        """Whether the drone remembers an anomaly the base has not acknowledged."""
        ids, _, _ = self.known(drone_index)
        return bool((~self.acked[drone_index, ids]).any())

    # --- Metrics ----------------------------------------------------------

    def metrics(self) -> dict[str, int]:
        """Counts for the current tick."""
        intruders = self.anomalous
        return {
            "active_anomalies": int((self.active & intruders).sum()),
            "watched_anomalies": int((self.seen & intruders[None, :]).any(axis=0).sum()),
            "anomalies_arrived": int((intruders & (self.arrival <= self.tick)).sum()),
            "anomalies_detected": int((self.first_seen >= 0).sum()),
            "anomalies_reported": int((self.reported_at >= 0).sum()),
            "authorized_identified": int(self.identified.sum()),
            "handoffs": self.handoffs,
            "releases": self.releases,
        }

    def summary(self) -> dict[str, float]:
        """Episode results so far. Means over no events are ``nan``."""
        arrived = self.anomalous & (self.arrival <= self.tick)
        detected = arrived & (self.first_seen >= 0)
        reported = arrived & (self.reported_at >= 0)
        n_arrived = int(arrived.sum())

        def mean(values: np.ndarray) -> float:
            return float(values.mean()) if values.size else float("nan")

        active_ticks = int(self.active_ticks.sum())
        return {
            "anomalies": float(n_arrived),
            "detection_rate": detected.sum() / n_arrived if n_arrived else float("nan"),
            "report_rate": reported.sum() / n_arrived if n_arrived else float("nan"),
            "detection_delay": mean(self.first_seen[detected] - self.arrival[detected]),
            "report_delay": mean(self.reported_at[reported] - self.first_seen[reported]),
            "tracking_share": (
                self.watched_ticks.sum() / active_ticks if active_ticks else float("nan")
            ),
            "handoffs": float(self.handoffs),
            "releases": float(self.releases),
        }

    # --- Walking ----------------------------------------------------------

    def _place(self, k: int, point: np.ndarray) -> None:
        self.positions[k] = point
        self.targets[k] = point
        self.active[k] = True

    def _walk(self, k: int) -> None:
        """One step toward the current waypoint; pick a new one on arrival."""
        speed = self.config.walk_speed
        offset = self.targets[k] - self.positions[k]
        distance = float(np.linalg.norm(offset))
        if distance <= speed:
            self.positions[k] = self.targets[k]
            self.targets[k] = self._next_waypoint(self.positions[k])
        else:
            self.positions[k] = self.positions[k] + offset / distance * speed

    def _next_waypoint(self, start: np.ndarray, attempts: int = 20) -> np.ndarray:
        """Random open point reachable in a straight line, or stay put."""
        origin = (float(start[0]), float(start[1]), 0.0)
        for _ in range(attempts):
            candidate = self._open_point()
            if not self.map.path_collides(origin, (candidate[0], candidate[1], 0.0)):
                return candidate
        return start.copy()

    def _open_point(self) -> np.ndarray:
        point = self.map.random_open_point(self.rng, altitude=0.0)
        return point[:2].copy()

    def _edge_point(self, attempts: int = 20) -> np.ndarray:
        """Random open point on the border of the map, where intruders come in."""
        width, height = self.map.width, self.map.height
        for _ in range(attempts):
            along = float(self.rng.random())
            side = int(self.rng.integers(4))
            x, y = [
                (along * width, 0.0),
                (along * width, height),
                (0.0, along * height),
                (width, along * height),
            ][side]
            if not self.map.is_blocked((x, y, 0.0)):
                return np.array([x, y], dtype=np.float64)
        return self._open_point()
