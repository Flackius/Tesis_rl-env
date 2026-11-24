"""Watch the swarm fly, in a window or saved as a GIF.

The window has three panels: the territory map from above, a 3D view you can
rotate with the mouse, and explored / claimed / speed curves. Episodes run one
after another until you close the window, and each one prints a summary line.

    python scripts/watch.py                                   # heatmap_walk on city
    python scripts/watch.py --policy aim_random_walk --map scattered_islands --n-drones 6
    python scripts/watch.py --policy heatmap_respond              # scripted intruder response
    python scripts/watch.py --model runs/<run>/model.zip      # a trained policy
    python scripts/watch.py --model runs/<run>/model.zip --save out.gif

Keys: space pauses, up/down change the speed, n skips to the next episode.

With --model, the scenario saved next to the model (config.json) is reused;
--map, --n-drones and --ticks override it, e.g. to try the policy on a map it
was not trained on. Models trained before anomalies existed run without them.
"""

from __future__ import annotations

import os

# Must run before numpy is imported (see swarm_env/__init__.py).
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import argparse
import math
import sys
from pathlib import Path

from swarm_env.baselines import available_baselines
from swarm_env.maps import available_maps
from swarm_env.rollout import MODEL_POLICY, load_run_config, make_actor
from swarm_env.world import SwarmConfig, SwarmWorld


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--policy",
        default=None,
        choices=available_baselines() + [MODEL_POLICY],
        help="baseline to fly (default: heatmap_walk, or ppo when --model is given)",
    )
    parser.add_argument("--model", type=Path, default=None, help="trained SB3 model .zip")
    parser.add_argument("--stochastic", action="store_true", help="sample PPO actions")
    parser.add_argument("--map", default=None, choices=available_maps())
    parser.add_argument("--n-drones", type=int, default=None)
    parser.add_argument("--ticks", type=int, default=None, help="episode length")
    parser.add_argument("--spawn-jitter", type=float, default=None)
    parser.add_argument("--no-anomalies", action="store_true",
                        help="no ground traffic and no intruders")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--view", default="territory", choices=["territory", "idleness"],
                        help="what the top-down panel paints (default: territory owners)")
    parser.add_argument("--layout", default="full", choices=["full", "top"],
                        help="'top' drops the 3D and metrics panels and draws much faster")
    parser.add_argument("--speed", type=int, default=None,
                        help="ticks advanced per frame (default: 2 live, 5 when saving)")
    parser.add_argument("--interval", type=int, default=30, help="ms between live frames")
    parser.add_argument("--save", type=Path, default=None,
                        help="record one episode to this .gif instead of opening a window")
    parser.add_argument("--fps", type=int, default=20, help="GIF frame rate")
    parser.add_argument("--dpi", type=int, default=None,
                        help="figure resolution (default: 100 live, 70 when saving)")
    args = parser.parse_args()

    if args.model is not None:
        if args.policy not in (None, MODEL_POLICY):
            parser.error("--model runs the trained policy; drop --policy or use --policy ppo")
        if not args.model.is_file():
            parser.error(f"model not found: {args.model}")
        args.policy = MODEL_POLICY
    elif args.policy == MODEL_POLICY:
        parser.error("--policy ppo needs --model path/to/model.zip")
    elif args.policy is None:
        args.policy = "heatmap_walk"

    if args.save is not None and args.save.suffix.lower() != ".gif":
        parser.error("--save only writes .gif files (ffmpeg is not required)")

    return args


def build_config(args: argparse.Namespace) -> SwarmConfig:
    """Trained scenario if there is one, then the command-line overrides."""
    config = (load_run_config(args.model) if args.model else None) or SwarmConfig()

    overrides = {
        "map": args.map,
        "n_drones": args.n_drones,
        "max_ticks": args.ticks,
        "spawn_jitter": args.spawn_jitter,
    }
    overrides = {key: value for key, value in overrides.items() if value is not None}
    if args.no_anomalies:
        overrides["anomalies"] = None
    return config.with_(**overrides) if overrides else config


class Playback:
    """Advances the world with an actor, one frame's worth of ticks at a time."""

    def __init__(self, world: SwarmWorld, actor, seed: int, speed: int) -> None:
        self.world = world
        self.actor = actor
        self.seed = seed
        self.speed = max(1, speed)
        self.episode = 0
        self.paused = False
        self._start_episode()

    def _start_episode(self) -> None:
        episode_seed = self.seed + self.episode
        self.world.reset(seed=episode_seed)
        self.actor.reset(seed=episode_seed)
        self._idleness_sum = 0.0
        self._blocked = 0
        self._drone_collisions = 0

    def advance(self, loop: bool = True) -> None:
        """Run ``speed`` ticks; at the end of an episode, report and maybe restart."""
        for _ in range(self.speed):
            if self.world.truncated:
                if not loop:
                    return
                self.next_episode()
            _, metrics = self.world.step(self.actor(self.world))
            self._idleness_sum += metrics["mean_idleness"]
            self._blocked += metrics["blocked_moves"]
            self._drone_collisions += metrics["drone_collisions"]

    def next_episode(self) -> None:
        if self.world.tick_count > 0:
            self.report()
        self.episode += 1
        self._start_episode()

    def report(self) -> None:
        world = self.world
        ticks = max(world.tick_count, 1)
        moves = ticks * world.n_drones
        m = world.metrics()
        print(
            f"episode {self.episode + 1}: "
            f"explored {m['coverage_fraction']:6.1%}  "
            f"claimed {m['claimed_fraction']:6.1%}  "
            f"intrusion {m['intrusion_rate']:5.1%}  "
            f"speed {m['mean_speed']:4.1f}  "
            f"drone collisions {self._drone_collisions / moves:5.2%}  "
            f"blocked {self._blocked / moves:5.1%}  "
            f"mean idleness {self._idleness_sum / ticks:6.1f}  "
            f"({ticks} ticks)",
            flush=True,
        )
        if world.anomalies is not None:
            print(
                f"  intruders: {m['anomalies_arrived']} arrived, "
                f"{m['anomalies_detected']} detected, {m['anomalies_reported']} reported, "
                f"in view {world.anomalies.summary()['tracking_share']:.0%} of their time",
                flush=True,
            )


def run_live(renderer, playback: Playback, interval: int) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    def on_key(event) -> None:
        if event.key == " ":
            playback.paused = not playback.paused
        elif event.key == "up":
            playback.speed = min(playback.speed * 2, 64)
        elif event.key == "down":
            playback.speed = max(playback.speed // 2, 1)
        elif event.key == "n":
            playback.next_episode()
        else:
            return
        print(f"[{'paused' if playback.paused else 'playing'}, "
              f"{playback.speed} ticks/frame]", flush=True)

    def frame(_):
        if not playback.paused:
            playback.advance()
        renderer.update()
        return []

    renderer.figure.canvas.mpl_connect("key_press_event", on_key)
    # Kept in a local so it is not garbage-collected while the window is open.
    animation = FuncAnimation(
        renderer.figure, frame, interval=interval, cache_frame_data=False, blit=False
    )
    plt.show()
    del animation


def record_gif(renderer, playback: Playback, path: Path, fps: int) -> None:
    """Record exactly one episode, frame by frame, into an animated GIF."""
    from PIL import Image

    world = playback.world
    total = math.ceil(world.config.max_ticks / playback.speed) + 1
    frames: list = []
    last_percent = -10

    while True:
        renderer.update()
        rgb = renderer.to_rgb()
        # Palette frames keep a long recording in memory at a fraction of RGBA.
        frames.append(Image.fromarray(rgb).quantize(colors=256, method=Image.Quantize.FASTOCTREE))

        percent = int(100 * len(frames) / total)
        if percent >= last_percent + 10:
            print(f"  recording... {min(percent, 100)}%", flush=True)
            last_percent = percent

        if world.truncated:
            break
        playback.advance(loop=False)

    path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        path,
        save_all=True,
        append_images=frames[1:],
        duration=max(1, round(1000 / fps)),
        loop=0,
    )
    playback.report()
    print(f"saved {len(frames)} frames to {path}")


def main() -> None:
    args = parse_args()
    saving = args.save is not None

    import matplotlib

    if saving:
        matplotlib.use("Agg")  # no window needed, and works without a display

    from swarm_env.render import WorldRenderer

    config = build_config(args)
    world = SwarmWorld(config)
    actor = make_actor(
        world,
        args.policy,
        model_path=args.model,
        seed=args.seed,
        deterministic=not args.stochastic,
    )

    title = f"ppo ({args.model.parent.name})" if args.model else args.policy
    print(world.map.describe())
    print(f"policy: {title}   drones: {config.n_drones}   ticks/episode: {config.max_ticks}")

    speed = args.speed or (5 if saving else 2)
    dpi = args.dpi or (70 if saving else 100)
    renderer = WorldRenderer(
        world, layout=args.layout, title=title, top_view=args.view, dpi=dpi
    )
    playback = Playback(world, actor, seed=args.seed, speed=speed)

    try:
        if saving:
            record_gif(renderer, playback, args.save, args.fps)
        else:
            print("space: pause   up/down: speed   n: next episode   close the window to quit")
            run_live(renderer, playback, args.interval)
    except KeyboardInterrupt:
        sys.exit(130)
    finally:
        renderer.close()


if __name__ == "__main__":
    main()
