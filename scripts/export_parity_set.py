"""Export a policy to ONNX together with a set of real observations, so the
Elixir side (``elixir/swarm_policy``) can check it acts exactly like SB3.

The model flies a few full episodes in its own scenario. Every drone's
observation at every tick is recorded with the action Stable-Baselines3 takes
for it. Files written to ``--output``:

    policy.onnx            the exported actor (see export_onnx.py)
    observations.f32       float32 little-endian, shape (n, obs_size), row-major
    actions.f32            float32 little-endian, shape (n, 3), SB3 actions
    parity.json            shapes, source model, episodes and the ONNX error

Raw float32 is used because Nx reads it directly with ``Nx.from_binary``.

    python scripts/export_parity_set.py \
        --model runs/anomalies_keep/checkpoints/ppo_1400000_steps.zip \
        --output elixir/swarm_policy/priv/p4
"""

from __future__ import annotations

import os

# Must run before numpy is imported (see swarm_env/__init__.py).
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_onnx import export  # noqa: E402

from swarm_env.rollout import ModelActor, load_run_config  # noqa: E402
from swarm_env.world import SwarmWorld  # noqa: E402


def record(model_path: Path, episodes: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Observations and SB3 actions of every drone at every tick."""
    config = load_run_config(model_path)
    if config is None:
        raise SystemExit(f"no config.json next to {model_path}")
    observations, actions = [], []
    for episode in range(episodes):
        world = SwarmWorld(config)
        world.reset(seed=seed + episode)
        actor = ModelActor(world, model_path)
        while not world.truncated:
            obs = actor.observations.build_all().astype(np.float32)
            action, _ = actor.model.predict(obs, deterministic=True)
            observations.append(obs)
            actions.append(np.asarray(action, dtype=np.float32))
            world.step(np.asarray(action, dtype=np.float64))
    return np.concatenate(observations), np.concatenate(actions)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="SB3 .zip model")
    parser.add_argument("--output", type=Path, required=True, help="output directory")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    onnx_path = args.output / "policy.onnx"
    obs_size, action_size = export(args.model, onnx_path, args.opset)

    observations, actions = record(args.model, args.episodes, args.seed)
    observations.astype("<f4").tofile(args.output / "observations.f32")
    actions.astype("<f4").tofile(args.output / "actions.f32")

    import onnxruntime as ort

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    onnx_actions = session.run(None, {"observation": observations})[0]
    error = float(np.max(np.abs(onnx_actions - actions)))

    info = {
        "model": args.model.as_posix(),
        "episodes": args.episodes,
        "first_seed": args.seed,
        "samples": int(observations.shape[0]),
        "observation_size": obs_size,
        "action_size": action_size,
        "onnxruntime_python_max_abs_error": error,
    }
    (args.output / "parity.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
