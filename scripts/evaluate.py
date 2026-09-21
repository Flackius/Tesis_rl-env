"""Compare a trained policy against the classical baselines on the patrol task.

Runs each policy for a number of episodes on the same map, with the same seeds,
and reports the metrics that matter for a territorial patrol:

* **explored** - share of patrollable ground the swarm has seen at least once;
* **claimed** - share owned by some drone at the end of the episode;
* **late intrusion** - over the last quarter of the episode, the share of what
  drones see that belongs to another drone (low = clean sub-zones);
* **late speed** - mean speed over the last quarter (low = the swarm settled);
* **mean idleness** - average ticks since each cell was last observed;
* **drone coll.** / **blocked** - share of moves stopped by a drone / building.

Usage::

    python scripts/evaluate.py --map city --n-drones 4
    python scripts/evaluate.py --model runs/ppo_city_4drones_seed0/model.zip
    python scripts/evaluate.py --model runs/.../model.zip --render out/frames
"""

from __future__ import annotations

import os

# Before numpy loads: avoids an OpenMP clash with torch on Windows/Anaconda.
# See the note at the top of swarm_env/__init__.py.
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import argparse
import json
from pathlib import Path

import numpy as np

from swarm_env.baselines import available_baselines
from swarm_env.coverage import SensorSpec
from swarm_env.maps import available_maps
from swarm_env.rollout import make_actor
from swarm_env.world import SwarmConfig, SwarmWorld


def build_config(args: argparse.Namespace) -> SwarmConfig:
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

    trace: dict[str, list[float]] = {"mean_idleness": [], "intrusion_rate": [], "mean_speed": []}
    blocked = 0
    drone_collisions = 0
    total_reward = 0.0

    for _ in range(world.config.max_ticks):
        rewards, metrics = world.step(actor(world))
        total_reward += float(rewards.sum())
        for key, series in trace.items():
            series.append(metrics[key])
        blocked += metrics["blocked_moves"]
        drone_collisions += metrics["drone_collisions"]
        if on_step is not None:
            on_step(world)

    ticks = world.config.max_ticks
    # The last quarter of the episode is where a territorial swarm has settled.
    late = slice(-max(1, ticks // 4), None)
    return {
        "coverage_fraction": world.coverage.coverage_fraction(),
        "claimed_fraction": world.metrics()["claimed_fraction"],
        "late_intrusion": float(np.mean(trace["intrusion_rate"][late])),
        "late_speed": float(np.mean(trace["mean_speed"][late])),
        "mean_idleness": float(np.mean(trace["mean_idleness"])),
        "max_idleness": world.coverage.max_idleness_now(),
        "drone_collision_rate": drone_collisions / (ticks * world.n_drones),
        "blocked_rate": blocked / (ticks * world.n_drones),
        "mean_altitude": float(world.positions[:, 2].mean()),
        "swarm_reward": total_reward,
    }


def format_table(results: dict[str, dict[str, float]]) -> str:
    columns = [
        ("policy", "policy", 18, "{:<18}"),
        ("explored", "coverage_fraction", 9, "{:>9.1%}"),
        ("claimed", "claimed_fraction", 8, "{:>8.1%}"),
        ("late intrusion", "late_intrusion", 15, "{:>15.1%}"),
        ("late speed", "late_speed", 11, "{:>11.2f}"),
        ("mean idleness", "mean_idleness", 14, "{:>14.1f}"),
        ("drone coll.", "drone_collision_rate", 12, "{:>12.2%}"),
        ("blocked", "blocked_rate", 8, "{:>8.1%}"),
        ("reward", "swarm_reward", 10, "{:>10.1f}"),
    ]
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
    parser.add_argument("--model", type=Path, default=None, help="trained SB3 model")
    parser.add_argument("--stochastic", action="store_true", help="sample instead of arg-max")
    parser.add_argument(
        "--baselines",
        nargs="*",
        default=["random_walk", "aim_random_walk", "heatmap_walk"],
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

        results[name] = {
            key: float(np.mean([m[key] for m in episode_metrics]))
            for key in episode_metrics[0]
        }

    print(f"\nmap={args.map}  drones={args.n_drones}  ticks={args.ticks}  "
          f"episodes={args.episodes}\n")
    print(format_table(results))

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nwrote {args.json}")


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
        # The renderer reuses one figure across frames, so it is not closed here.
        renderer.figure.savefig(directory / f"frame_{state['saved']:05d}.png", dpi=90)
        state["saved"] += 1

    return on_step


if __name__ == "__main__":
    main()
