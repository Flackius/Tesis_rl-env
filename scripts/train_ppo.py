"""Train the shared drone policy with PPO.

Each drone is one sub-environment of the same world, so one network learns from
all of them. The trained model maps one drone's observation to its action.

    python scripts/train_ppo.py --map city --n-drones 4 --timesteps 600000
    tensorboard --logdir runs/
"""

from __future__ import annotations

import os

# Must run before numpy is imported (see swarm_env/__init__.py).
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import argparse
import json
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback

from swarm_env.anomalies import AnomalyConfig
from swarm_env.coverage import SensorSpec
from swarm_env.maps import available_maps
from swarm_env.rollout import config_to_dict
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
        infos = self.locals.get("infos") or []
        if not infos:
            return True
        # Episode ends are rare, so they are logged even off the log_freq beat.
        if self.n_calls % self.log_freq != 0 and "episode" not in infos[0]:
            return True

        info = infos[0]
        for key in (
            "coverage_fraction",
            "claimed_fraction",
            "intrusion_rate",
            "mean_speed",
            "mean_idleness",
            "mean_altitude",
        ):
            if key in info:
                self.logger.record(f"patrol/{key}", float(info[key]))

        for flag in ("blocked", "drone_blocked"):
            rate = float(np.mean([bool(i.get(flag, False)) for i in infos]))
            self.logger.record(f"patrol/{flag}_rate", rate)

        # Anomaly results only exist once an episode is over.
        episode = info.get("episode") or {}
        for key in ("detection_rate", "report_rate", "detection_delay", "report_delay",
                    "tracking_share", "handoffs", "releases"):
            value = episode.get(key)
            if value is not None and not np.isnan(value):
                self.logger.record(f"anomalies/{key}", float(value))
        return True


def build_config(args: argparse.Namespace) -> SwarmConfig:
    return SwarmConfig(
        map=args.map,
        n_drones=args.n_drones,
        max_step=args.max_step,
        drone_radius=args.drone_radius,
        comm_radius=args.comm_radius,
        cell_size=args.cell_size,
        max_idleness=args.max_idleness,
        max_ticks=args.max_ticks,
        familiarity_decay=args.familiarity_decay,
        claim_threshold=args.claim_threshold,
        random_building_heights=not args.fixed_heights,
        building_height_range=(args.height_min, args.height_max),
        spawn_spacing=args.spawn_spacing,
        spawn_jitter=args.spawn_jitter,
        communication=not args.no_comm,
        anomalies=None if args.no_anomalies else AnomalyConfig(
            n_authorized=args.n_authorized,
            n_intruders=args.n_intruders,
            walk_speed=args.walk_speed,
            base_range=args.base_range,
            handoff=not args.no_handoff,
            handoff_confirm=args.handoff_confirm,
        ),
        sensor=SensorSpec(
            fov_deg=args.fov,
            min_scan_altitude=args.min_scan_altitude,
            max_scan_altitude=args.max_scan_altitude,
        ),
        rewards=RewardWeights(
            exploration=args.w_exploration,
            territory=args.w_territory,
            intrusion=args.w_intrusion,
            territory_patrol=args.w_territory_patrol,
            coverage=args.w_coverage,
            collision=args.w_collision,
            drone_collision=args.w_drone_collision,
            step=args.w_step,
            altitude_energy=args.w_altitude,
            global_idleness=args.w_global_idleness,
            anomaly_detection=args.w_anomaly_detection,
            anomaly_tracking=args.w_anomaly_tracking,
            anomaly_keep=args.w_anomaly_keep,
            anomaly_release=args.w_anomaly_release,
            anomaly_report=args.w_anomaly_report,
        ),
    )


def tensorboard_dir(run_dir: Path) -> str | None:
    """Where to write TensorBoard logs, or None if TensorBoard isn't installed
    (SB3 would raise instead of just skipping the logs)."""
    try:
        import tensorboard  # noqa: F401
    except ImportError:
        print("tensorboard is not installed, logging to stdout only "
              "(pip install tensorboard to enable it)")
        return None
    return str(run_dir / "tb")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)

    scenario = parser.add_argument_group("scenario")
    scenario.add_argument("--map", default="city", choices=available_maps())
    scenario.add_argument("--n-drones", type=int, default=4)
    scenario.add_argument("--max-ticks", type=int, default=1000)
    scenario.add_argument("--max-step", type=float, default=5.0)
    scenario.add_argument("--drone-radius", type=float, default=5.0,
                          help="sphere radius of each drone; 0 = Elixir-style points")
    scenario.add_argument("--comm-radius", type=float, default=150.0,
                          help="radio range (the Elixir simulator uses 50)")
    scenario.add_argument("--cell-size", type=float, default=20.0)
    scenario.add_argument("--max-idleness", type=float, default=200.0)
    scenario.add_argument("--spawn-spacing", type=float, default=None)
    scenario.add_argument("--spawn-jitter", type=float, default=0.0)
    scenario.add_argument("--no-comm", action="store_true",
                          help="drones exchange nothing: no positions, no maps")
    scenario.add_argument("--fixed-heights", action="store_true",
                          help="keep each map's nominal roof heights instead of random ones")
    scenario.add_argument("--height-min", type=float, default=30.0)
    scenario.add_argument("--height-max", type=float, default=180.0)

    anomalies = parser.add_argument_group("anomalies")
    anomalies.add_argument("--no-anomalies", action="store_true",
                           help="no ground traffic and no intruders (old observation)")
    anomalies.add_argument("--n-intruders", type=int, default=3)
    anomalies.add_argument("--n-authorized", type=int, default=3)
    anomalies.add_argument("--walk-speed", type=float, default=1.5)
    anomalies.add_argument("--base-range", type=float, default=None,
                           help="radio range of the base station (default: --comm-radius)")
    anomalies.add_argument("--no-handoff", action="store_true",
                           help="no tracker per intruder: everyone watching it shares the reward")
    anomalies.add_argument("--handoff-confirm", type=int, default=10,
                           help="ticks a drone must keep an intruder in view before taking it over")

    territory = parser.add_argument_group("territory")
    territory.add_argument("--familiarity-decay", type=float, default=0.995)
    territory.add_argument("--claim-threshold", type=float, default=0.5)

    sensor = parser.add_argument_group("sensor")
    sensor.add_argument("--fov", type=float, default=90.0)
    sensor.add_argument("--min-scan-altitude", type=float, default=10.0)
    sensor.add_argument("--max-scan-altitude", type=float, default=120.0)

    rewards = parser.add_argument_group("reward weights")
    rewards.add_argument("--w-exploration", type=float, default=1.0)
    rewards.add_argument("--w-territory", type=float, default=0.5)
    rewards.add_argument("--w-intrusion", type=float, default=0.5)
    rewards.add_argument("--w-territory-patrol", type=float, default=1.0,
                         help="pay for refreshing stale ground of one's own zone; "
                              "keeps settled drones sweeping instead of hovering")
    rewards.add_argument("--w-coverage", type=float, default=0.0,
                         help="previous whole-map patrol reward, for comparison")
    rewards.add_argument("--w-collision", type=float, default=0.5)
    rewards.add_argument("--w-drone-collision", type=float, default=1.0)
    rewards.add_argument("--w-step", type=float, default=0.0)
    rewards.add_argument("--w-altitude", type=float, default=0.0)
    rewards.add_argument("--w-global-idleness", type=float, default=0.0)
    rewards.add_argument("--w-anomaly-detection", type=float, default=10.0)
    rewards.add_argument("--w-anomaly-tracking", type=float, default=1.0)
    rewards.add_argument("--w-anomaly-keep", type=float, default=1.0,
                         help="per tick for keeping at least one of one's intruders in view")
    rewards.add_argument("--w-anomaly-release", type=float, default=2.0,
                         help="penalty for losing an intruder long enough to drop it")
    rewards.add_argument("--w-anomaly-report", type=float, default=5.0)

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
                "swarm": config_to_dict(config),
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
