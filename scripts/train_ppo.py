"""Train a shared patrol policy with PPO.

Every drone of the swarm is a sub-environment of one shared world, so a single
network is trained on ``n_drones`` streams of local experience. The result is a
policy that maps *one* drone's local observation to *one* drone's action, which
is what gets exported to ONNX for Ortex.

Usage::

    python scripts/train_ppo.py --map city --n-drones 4 --timesteps 500000
    tensorboard --logdir runs/
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback

from swarm_env.coverage import SensorSpec
from swarm_env.maps import available_maps
from swarm_env.vec_env import SwarmPatrolVecEnv
from swarm_env.world import RewardWeights, SwarmConfig


class PatrolMetricsCallback(BaseCallback):
    """Logs the patrol metrics of the shared world to TensorBoard.

    Reward alone does not say whether the swarm patrols well; these are the
    numbers that make a run comparable with the classical baselines.
    """

    def __init__(self, log_freq: int = 1000) -> None:
        super().__init__()
        self.log_freq = log_freq

    def _on_step(self) -> bool:
        if self.n_calls % self.log_freq != 0:
            return True

        infos = self.locals.get("infos") or []
        if not infos:
            return True

        info = infos[0]
        for key in ("mean_idleness", "max_idleness", "coverage_fraction", "mean_altitude"):
            if key in info:
                self.logger.record(f"patrol/{key}", float(info[key]))

        blocked = float(np.mean([bool(i.get("blocked", False)) for i in infos]))
        self.logger.record("patrol/blocked_rate", blocked)
        return True


def build_config(args: argparse.Namespace) -> SwarmConfig:
    return SwarmConfig(
        map=args.map,
        n_drones=args.n_drones,
        max_step=args.max_step,
        detection_radius=args.detection_radius,
        cell_size=args.cell_size,
        max_idleness=args.max_idleness,
        max_ticks=args.max_ticks,
        spawn_jitter=args.spawn_jitter,
        share_coverage=not args.no_sharing,
        sensor=SensorSpec(
            fov_deg=args.fov,
            min_scan_altitude=args.min_scan_altitude,
            max_scan_altitude=args.max_scan_altitude,
        ),
        rewards=RewardWeights(
            coverage=args.w_coverage,
            collision=args.w_collision,
            step=args.w_step,
            altitude_energy=args.w_altitude,
            global_idleness=args.w_global_idleness,
        ),
    )


def tensorboard_dir(run_dir: Path) -> str | None:
    """TensorBoard log directory, or ``None`` when TensorBoard is not installed.

    SB3 raises rather than degrading, and TensorBoard is only an optional extra,
    so a run should not die for want of a log viewer.
    """
    try:
        import tensorboard  # noqa: F401
    except ImportError:
        print("tensorboard is not installed — logging to stdout only "
              "(pip install tensorboard to enable it)")
        return None
    return str(run_dir / "tb")


def config_to_json(config: SwarmConfig) -> dict:
    """Serialise a config, keeping the map as its registry name."""
    data = asdict(config)
    data["map"] = config.map if isinstance(config.map, str) else config.map.name
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)

    scenario = parser.add_argument_group("scenario")
    scenario.add_argument("--map", default="city", choices=available_maps())
    scenario.add_argument("--n-drones", type=int, default=4)
    scenario.add_argument("--max-ticks", type=int, default=1000)
    scenario.add_argument("--max-step", type=float, default=5.0)
    scenario.add_argument("--detection-radius", type=float, default=50.0)
    scenario.add_argument("--cell-size", type=float, default=20.0)
    scenario.add_argument("--max-idleness", type=float, default=200.0)
    scenario.add_argument("--spawn-jitter", type=float, default=0.0)
    scenario.add_argument(
        "--no-sharing",
        action="store_true",
        help="disable the neighbour knowledge exchange",
    )

    sensor = parser.add_argument_group("sensor")
    sensor.add_argument("--fov", type=float, default=90.0)
    sensor.add_argument("--min-scan-altitude", type=float, default=10.0)
    sensor.add_argument("--max-scan-altitude", type=float, default=120.0)

    rewards = parser.add_argument_group("reward weights")
    rewards.add_argument("--w-coverage", type=float, default=1.0)
    rewards.add_argument("--w-collision", type=float, default=0.5)
    rewards.add_argument("--w-step", type=float, default=0.0)
    rewards.add_argument("--w-altitude", type=float, default=0.0)
    rewards.add_argument("--w-global-idleness", type=float, default=0.0)

    training = parser.add_argument_group("training")
    training.add_argument("--timesteps", type=int, default=500_000)
    training.add_argument("--seed", type=int, default=0)
    training.add_argument("--learning-rate", type=float, default=3e-4)
    training.add_argument("--n-steps", type=int, default=1024)
    training.add_argument("--batch-size", type=int, default=256)
    training.add_argument("--n-epochs", type=int, default=10)
    training.add_argument("--gamma", type=float, default=0.995)
    training.add_argument("--gae-lambda", type=float, default=0.95)
    training.add_argument("--ent-coef", type=float, default=0.005)
    training.add_argument("--device", default="auto")
    training.add_argument("--checkpoint-freq", type=int, default=0)

    output = parser.add_argument_group("output")
    output.add_argument("--run-name", default=None)
    output.add_argument("--output-dir", default="runs")

    args = parser.parse_args()

    config = build_config(args)
    run_name = args.run_name or f"ppo_{args.map}_{args.n_drones}drones_seed{args.seed}"
    run_dir = Path(args.output_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    env = SwarmPatrolVecEnv(config=config, seed=args.seed)
    print(env.world.map.describe())
    print(env.observations.describe_layout())
    print(f"training {args.timesteps} steps over {env.num_envs} drone streams")

    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=args.learning_rate,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=args.n_epochs,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        ent_coef=args.ent_coef,
        seed=args.seed,
        device=args.device,
        verbose=1,
        tensorboard_log=tensorboard_dir(run_dir),
    )

    callbacks: list[BaseCallback] = [PatrolMetricsCallback()]
    if args.checkpoint_freq > 0:
        callbacks.append(
            CheckpointCallback(
                save_freq=args.checkpoint_freq,
                save_path=str(run_dir / "checkpoints"),
                name_prefix="ppo",
            )
        )

    model.learn(total_timesteps=args.timesteps, callback=callbacks, progress_bar=False)

    model_path = run_dir / "model.zip"
    model.save(model_path)
    (run_dir / "config.json").write_text(
        json.dumps(
            {
                "swarm": config_to_json(config),
                "observation_size": env.observations.size,
                "training": vars(args),
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    env.close()

    print(f"\nsaved model to {model_path}")
    print(f"evaluate it with:  python scripts/evaluate.py --model {model_path}")
    print(f"export it with:    python scripts/export_onnx.py --model {model_path}")


if __name__ == "__main__":
    main()
