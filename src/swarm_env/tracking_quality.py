"""How well the swarm follows intruders, measured over one episode.

``AnomalyTracker.summary`` says how much of the time intruders were in view.
This module looks at two situations inside that time:

* several intruders in one camera: when a drone starts having two or more
  intruders in view, what it still has in view ``group_window`` ticks later.
  Keeping all of them is best; keeping at least one is the minimum asked for.
* handoffs: after a tracker passes an intruder on, whether the receiver keeps
  it in view, whether anyone loses sight of it right after, and whether it
  goes straight back to the drone that handed it over.

    quality = TrackingQuality(world)
    world.reset(seed=0)
    quality.reset()
    while not world.truncated:
        world.step(actor(world))
        quality.record()
    quality.summary()
"""

from __future__ import annotations

import numpy as np

from swarm_env.world import SwarmWorld


class TrackingQuality:
    """Records who sees which intruder every tick and summarises it.

    Args:
        world: the world to watch; it must have anomalies on.
        group_window: ticks after a drone starts having several intruders in
            view at which to check what it still sees.
        receiver_window: ticks after a handoff over which the receiver's view
            is measured.
        gap_window: ticks after a handoff in which nobody should lose sight of
            the intruder.
        bounce_window: a handoff back to the giver within this many ticks
            counts as a bounce.
    """

    def __init__(
        self,
        world: SwarmWorld,
        group_window: int = 30,
        receiver_window: int = 60,
        gap_window: int = 10,
        bounce_window: int = 120,
    ) -> None:
        if world.anomalies is None:
            raise ValueError("TrackingQuality needs a world with anomalies")
        self.world = world
        self.group_window = group_window
        self.receiver_window = receiver_window
        self.gap_window = gap_window
        self.bounce_window = bounce_window
        self.reset()

    def reset(self) -> None:
        """Forget the last episode. Call after ``world.reset``."""
        self.intruders = np.nonzero(self.world.anomalies.anomalous)[0]
        self.seen: list[np.ndarray] = []
        self.active: list[np.ndarray] = []
        self.ticks: list[int] = []

    def record(self) -> None:
        """Store the current tick. Call after every ``world.step``."""
        tracker = self.world.anomalies
        self.seen.append(tracker.seen[:, self.intruders].copy())
        self.active.append(tracker.active[self.intruders].copy())
        self.ticks.append(self.world.tick_count)

    def summary(self) -> dict[str, float]:
        """Episode results. Shares over no events are ``nan``."""
        nan = float("nan")
        if not self.seen:
            return {
                "group_events": 0.0, "group_keep_any": nan, "group_keep_share": nan,
                "handoff_receiver_view": nan, "handoff_continuous": nan, "handoff_bounce": nan,
            }
        seen = np.array(self.seen)  # (T, n, m)
        active = np.array(self.active)  # (T, m)
        return self._groups(seen, active) | self._handoffs(seen, active)

    def _groups(self, seen: np.ndarray, active: np.ndarray) -> dict[str, float]:
        count = seen.sum(axis=2)  # intruders in each drone's view, (T, n)
        n_ticks, n_drones, _ = seen.shape
        keep_any: list[bool] = []
        kept = left = 0
        for i in range(n_drones):
            several = count[:, i] >= 2
            starts = np.nonzero(several & np.r_[True, ~several[:-1]])[0]
            for t0 in starts:
                t1 = t0 + self.group_window
                if t1 >= n_ticks:
                    continue
                group = np.nonzero(seen[t0, i])[0]
                group = group[active[t1, group]]  # the ones that walked off the map don't count
                if group.size == 0:
                    continue
                still = int(seen[t1, i, group].sum())
                keep_any.append(still >= 1)
                kept += still
                left += group.size
        return {
            "group_events": float(len(keep_any)),
            "group_keep_any": float(np.mean(keep_any)) if keep_any else float("nan"),
            "group_keep_share": kept / left if left else float("nan"),
        }

    def _handoffs(self, seen: np.ndarray, active: np.ndarray) -> dict[str, float]:
        log = self.world.anomalies.handoff_log
        column = {int(k): j for j, k in enumerate(self.intruders)}
        index = {tick: t for t, tick in enumerate(self.ticks)}
        receiver_view: list[float] = []
        continuous: list[bool] = []
        bounced: list[bool] = []
        for tick, k, giver, receiver in log:
            t, j = index.get(tick), column.get(k)
            if t is None or j is None:
                continue
            after = np.arange(t + 1, min(len(self.ticks), t + 1 + self.receiver_window))
            after = after[active[after, j]]
            if after.size == 0:
                continue
            receiver_view.append(float(seen[after, receiver, j].mean()))
            near = after[after <= t + self.gap_window]
            continuous.append(bool(seen[near, :, j].any(axis=1).all()))
            bounced.append(any(
                k2 == k and receiver2 == giver and tick < tick2 <= tick + self.bounce_window
                for tick2, k2, _, receiver2 in log
            ))

        def mean(values: list) -> float:
            return float(np.mean(values)) if values else float("nan")

        return {
            "handoff_receiver_view": mean(receiver_view),
            "handoff_continuous": mean(continuous),
            "handoff_bounce": mean(bounced),
        }
