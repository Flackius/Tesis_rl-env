"""Compare a trained policy with the baselines, on the same map and seeds.

Columns:

* explored: share of the map seen at least once;
* claimed: share owned by some drone at the end;
* late intrusion: in the last quarter of the episode, share of what drones see
  that belongs to another drone (low means clean zones);
* late speed: mean speed in the last quarter;
* distance: path length flown per drone over the whole episode (energy proxy);
* mean idleness: average ticks since each cell was last seen;
* drone coll. / blocked: share of moves stopped by a drone / a building.

With anomalies on, a second table shows, per intruder that showed up:

* detected / reported: share seen by a drone / known at the base station;
* detect delay: ticks from arrival to the first sighting;
* report delay: ticks from the first sighting to the base;
* tracked: share of the time on the map that some drone had it in view;
* handoffs: times per episode a tracker passed an intruder to another drone;
* releases: times per episode a tracker lost an intruder long enough to drop it.

And a third one on how intruders are followed (see ``swarm_env.tracking_quality``):

* groups: times per episode a drone started having 2+ intruders in view;
* keep 1+: share of those where, 30 ticks later, it still had at least one;
* kept: share of those intruders it still had in view 30 ticks later;
* recv view: share of the 60 ticks after a handoff the receiver had it in view;
* no gap: share of handoffs after which somebody saw it every one of the next 10 ticks;
* bounced: share of handoffs that went back to the giver within 120 ticks.

    python scripts/evaluate.py --map city --n-drones 4
    python scripts/evaluate.py --model runs/<run>/model.zip
    python scripts/evaluate.py --model runs/<run>/model.zip --render out/frames
"""

from __future__ import annotations

import os

# Must run before numpy is imported (see swarm_env/__init__.py).
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import argparse
import dataclasses
import json
from pathlib import Path

import numpy as np

from swarm_env.baselines import available_baselines
from swarm_env.coverage import SensorSpec
from swarm_env.maps import available_maps
from swarm_env.rollout import load_run_config, make_actor
from swarm_env.tracking_quality import TrackingQuality
from swarm_env.world import SwarmConfig, SwarmWorld


def build_config(args: argparse.Namespace) -> SwarmConfig:
    """Scenario from the flags. Anomalies follow the model's own scenario, so a
    model trained without them still loads."""
    anomalies = SwarmConfig().anomalies
    trained = load_run_config(args.model) if args.model is not None else None
    if trained is not None:
        anomalies = trained.anomalies
    if args.no_anomalies:
        anomalies = None
    elif args.handoff_confirm is not None and anomalies is not None:
        anomalies = dataclasses.replace(anomalies, handoff_confirm=args.handoff_confirm)

    return SwarmConfig(
        map=args.map,
        n_drones=args.n_drones,
        max_ticks=args.ticks,
        spawn_jitter=args.spawn_jitter,
        sensor=SensorSpec(
            fov_deg=args.fov,
            min_scan_altitude=args.min_scan_altitude,
            max_scan_altitude=args.max_scan_altitude,
        ),
        anomalies=anomalies,
    )


def run_episode(
    world: SwarmWorld,
    actor,
    seed: int,
    on_step=None,
) -> dict[str, float]:
    """Run one episode and return its summary metrics.

    ``actor`` maps the world to an ``(n_drones, 3)`` action array; see
    :mod:`swarm_env.rollout`.
    """
    world.reset(seed=seed)
    actor.reset(seed=seed)
    quality = TrackingQuality(world) if world.anomalies is not None else None

    trace: dict[str, list[float]] = {"mean_idleness": [], "intrusion_rate": [], "mean_speed": []}
    blocked = 0
    drone_collisions = 0
    total_reward = 0.0
    distance = np.zeros(world.n_drones)

    for _ in range(world.config.max_ticks):
        before = world.positions.copy()
        rewards, metrics = world.step(actor(world))
        distance += np.linalg.norm(world.positions - before, axis=1)
        total_reward += float(rewards.sum())
        for key, series in trace.items():
            series.append(metrics[key])
        blocked += metrics["blocked_moves"]
        drone_collisions += metrics["drone_collisions"]
        if quality is not None:
            quality.record()
        if on_step is not None:
            on_step(world)

    ticks = world.config.max_ticks
    # By the last quarter of an episode the swarm should have settled.
    late = slice(-max(1, ticks // 4), None)
    summary = world.anomalies.summary() if world.anomalies is not None else {}
    if quality is not None:
        summary |= quality.summary()
    return summary | {
        "coverage_fraction": world.coverage.coverage_fraction(),
        "claimed_fraction": world.metrics()["claimed_fraction"],
        "late_intrusion": float(np.mean(trace["intrusion_rate"][late])),
        "late_speed": float(np.mean(trace["mean_speed"][late])),
        "mean_speed": float(np.mean(trace["mean_speed"])),
        "distance": float(distance.mean()),
        "mean_idleness": float(np.mean(trace["mean_idleness"])),
        "max_idleness": world.coverage.max_idleness_now(),
        "drone_collision_rate": drone_collisions / (ticks * world.n_drones),
        "blocked_rate": blocked / (ticks * world.n_drones),
        "mean_altitude": float(world.positions[:, 2].mean()),
        "swarm_reward": total_reward,
    }


PATROL_COLUMNS = [
    ("policy", "policy", 18, "{:<18}"),
    ("explored", "coverage_fraction", 9, "{:>9.1%}"),
    ("claimed", "claimed_fraction", 8, "{:>8.1%}"),
    ("late intrusion", "late_intrusion", 15, "{:>15.1%}"),
    ("late speed", "late_speed", 11, "{:>11.2f}"),
    ("distance", "distance", 9, "{:>9.0f}"),
    ("mean idleness", "mean_idleness", 14, "{:>14.1f}"),
    ("drone coll.", "drone_collision_rate", 12, "{:>12.2%}"),
    ("blocked", "blocked_rate", 8, "{:>8.1%}"),
    ("reward", "swarm_reward", 10, "{:>10.1f}"),
]

ANOMALY_COLUMNS = [
    ("policy", "policy", 18, "{:<18}"),
    ("intruders", "anomalies", 10, "{:>10.1f}"),
    ("detected", "detection_rate", 9, "{:>9.1%}"),
    ("reported", "report_rate", 9, "{:>9.1%}"),
    ("detect delay", "detection_delay", 13, "{:>13.1f}"),
    ("report delay", "report_delay", 13, "{:>13.1f}"),
    ("tracked", "tracking_share", 8, "{:>8.1%}"),
    ("handoffs", "handoffs", 9, "{:>9.1f}"),
    ("releases", "releases", 9, "{:>9.1f}"),
]

TRACKING_COLUMNS = [
    ("policy", "policy", 18, "{:<18}"),
    ("groups", "group_events", 7, "{:>7.1f}"),
    ("keep 1+", "group_keep_any", 8, "{:>8.0%}"),
    ("kept", "group_keep_share", 6, "{:>6.0%}"),
    ("recv view", "handoff_receiver_view", 10, "{:>10.0%}"),
    ("no gap", "handoff_continuous", 7, "{:>7.0%}"),
    ("bounced", "handoff_bounce", 8, "{:>8.0%}"),
]


def format_table(results: dict[str, dict[str, float]], columns=PATROL_COLUMNS) -> str:
    header = " ".join(f"{title:<{width}}" if key == "policy" else f"{title:>{width}}"
                      for title, key, width, _ in columns)
    lines = [header, "-" * len(header)]

    for name, metrics in results.items():
        cells = []
        for _, key, _, fmt in columns:
            cells.append(fmt.format(name if key == "policy" else metrics[key]))
        lines.append(" ".join(cells))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", default="city", choices=available_maps())
    parser.add_argument("--n-drones", type=int, default=4)
    parser.add_argument("--ticks", type=int, default=1000)
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--spawn-jitter", type=float, default=0.0)
    parser.add_argument("--fov", type=float, default=90.0)
    parser.add_argument("--min-scan-altitude", type=float, default=10.0)
    parser.add_argument("--max-scan-altitude", type=float, default=120.0)
    parser.add_argument("--no-anomalies", action="store_true",
                        help="no ground traffic and no intruders")
    parser.add_argument("--model", type=Path, default=None, help="trained SB3 model")
    parser.add_argument("--handoff-confirm", type=int, default=None,
                        help="override the handoff confirmation (default: the model's own)")
    parser.add_argument("--stochastic", action="store_true", help="sample instead of arg-max")
    parser.add_argument(
        "--baselines",
        nargs="*",
        default=["random_walk", "aim_random_walk", "heatmap_walk", "heatmap_respond", "heatmap_group"],
        choices=available_baselines(),
    )
    parser.add_argument("--render", type=Path, default=None, help="write PNG frames here")
    parser.add_argument("--render-every", type=int, default=10)
    parser.add_argument("--json", type=Path, default=None, help="write results as JSON")
    args = parser.parse_args()

    config = build_config(args)
    policies: list[str] = list(args.baselines)
    if args.model is not None:
        policies.append("ppo")

    results: dict[str, dict[str, float]] = {}
    for name in policies:
        episode_metrics: list[dict[str, float]] = []

        for episode in range(args.episodes):
            seed = args.seed + episode
            world = SwarmWorld(config)
            actor = make_actor(
                world,
                name,
                model_path=args.model,
                seed=seed,
                deterministic=not args.stochastic,
            )

            on_step = None
            if args.render is not None and episode == 0:
                on_step = make_frame_writer(world, args.render / name, args.render_every)

            episode_metrics.append(run_episode(world, actor, seed, on_step))

        # Delays are nan in an episode where nothing was detected or reported.
        results[name] = {
            key: _mean([m[key] for m in episode_metrics]) for key in episode_metrics[0]
        }

    print(f"\nmap={args.map}  drones={args.n_drones}  ticks={args.ticks}  "
          f"episodes={args.episodes}\n")
    print(format_table(results))
    if config.anomalies is not None:
        print()
        print(format_table(results, ANOMALY_COLUMNS))
        print()
        print(format_table(results, TRACKING_COLUMNS))

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nwrote {args.json}")


def _mean(values: list[float]) -> float:
    finite = [v for v in values if not np.isnan(v)]
    return float(np.mean(finite)) if finite else float("nan")


def make_frame_writer(world: SwarmWorld, directory: Path, every: int):
    """Return an ``on_step`` hook that saves PNG frames of the run."""
    from swarm_env.render import WorldRenderer

    directory.mkdir(parents=True, exist_ok=True)
    renderer = WorldRenderer(world)
    state = {"saved": 0}

    def on_step(w: SwarmWorld) -> None:
        if w.tick_count % every != 0:
            return
        renderer.draw("rgb_array")
        # The figure is reused for every frame, so don't close it here.
        renderer.figure.savefig(directory / f"frame_{state['saved']:05d}.png", dpi=90)
        state["saved"] += 1

    return on_step


if __name__ == "__main__":
    main()
