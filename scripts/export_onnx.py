"""Export a trained PPO policy to ONNX for inference from Elixir via Ortex.

The exported graph is the deterministic actor only — one drone's local
observation in, one drone's action out. No critic, no sampling, no Python:

    input   observation  float32[batch, obs_size]   values in [-1, 1]
    output  action       float32[batch, 3]          values in [-1, 1]

The action is the normalised velocity command; the Elixir side multiplies it by
the step size to get a displacement, exactly as
:meth:`swarm_env.world.SwarmWorld.step` does.

Usage::

    python scripts/export_onnx.py --model runs/ppo_city_4drones_seed0/model.zip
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
import torch as th
from stable_baselines3 import PPO


class DeterministicActor(th.nn.Module):
    """Wraps an SB3 policy so the graph has a single input and a single output.

    ``_predict`` returns the distribution's mode for a Gaussian policy, i.e. the
    deterministic action. The output is clamped to ``[-1, 1]`` so consumers get
    a directly usable command: SB3 does not squash a ``Box`` action space, it
    relies on the environment clipping, and the Elixir side should not have to
    reimplement that.
    """

    def __init__(self, policy: th.nn.Module) -> None:
        super().__init__()
        self.policy = policy

    def forward(self, observation: th.Tensor) -> th.Tensor:
        action = self.policy._predict(observation, deterministic=True)
        return th.clamp(action, -1.0, 1.0)


def export(model_path: Path, output_path: Path, opset: int) -> tuple[int, int]:
    model = PPO.load(model_path, device="cpu")
    policy = model.policy
    policy.set_training_mode(False)

    obs_size = int(np.prod(model.observation_space.shape))
    action_size = int(np.prod(model.action_space.shape))

    actor = DeterministicActor(policy)
    dummy = th.zeros(1, obs_size, dtype=th.float32)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    th.onnx.export(
        actor,
        dummy,
        str(output_path),
        input_names=["observation"],
        output_names=["action"],
        # Ortex batches drones together, so the batch axis stays dynamic.
        dynamic_axes={"observation": {0: "batch"}, "action": {0: "batch"}},
        opset_version=opset,
        do_constant_folding=True,
        # The TorchScript exporter is pinned deliberately: the newer
        # torch.export path needs onnxscript, and this one already reproduces
        # Stable-Baselines3 to ~1e-7 (checked by `verify` below).
        dynamo=False,
    )
    return obs_size, action_size


def verify(model_path: Path, output_path: Path, obs_size: int, tolerance: float) -> float:
    """Check the ONNX graph against Stable-Baselines3 on random observations."""
    import onnxruntime as ort

    model = PPO.load(model_path, device="cpu")
    session = ort.InferenceSession(str(output_path), providers=["CPUExecutionProvider"])

    rng = np.random.default_rng(0)
    observations = rng.uniform(-1.0, 1.0, size=(16, obs_size)).astype(np.float32)

    onnx_actions = session.run(None, {"observation": observations})[0]
    sb3_actions, _ = model.predict(observations, deterministic=True)

    error = float(np.max(np.abs(onnx_actions - sb3_actions)))
    if error > tolerance:
        raise SystemExit(
            f"ONNX output diverges from Stable-Baselines3 by {error:.2e} "
            f"(tolerance {tolerance:.0e})"
        )
    return error


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="SB3 .zip model")
    parser.add_argument("--output", type=Path, default=None, help="target .onnx path")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--tolerance", type=float, default=1e-4)
    parser.add_argument("--skip-verify", action="store_true")
    args = parser.parse_args()

    output_path = args.output or args.model.with_suffix(".onnx")
    obs_size, action_size = export(args.model, output_path, args.opset)
    print(f"exported {output_path}")
    print(f"  observation: float32[batch, {obs_size}]")
    print(f"  action:      float32[batch, {action_size}]  (in [-1, 1])")

    if not args.skip_verify:
        error = verify(args.model, output_path, obs_size, args.tolerance)
        print(f"  verified against Stable-Baselines3, max abs error {error:.2e}")

    signature = {
        "input_name": "observation",
        "output_name": "action",
        "observation_size": obs_size,
        "action_size": action_size,
        "opset": args.opset,
        "notes": (
            "Action is a normalised velocity command; multiply by "
            "(max_step, max_step, max_vertical_step) to get a displacement."
        ),
    }
    signature_path = output_path.with_suffix(".signature.json")
    signature_path.write_text(json.dumps(signature, indent=2), encoding="utf-8")
    print(f"  wrote {signature_path}")

    print(
        "\nOrtex usage:\n"
        f'    model = Ortex.load("{output_path.name}")\n'
        "    {[action]} = Ortex.run(model, {observation})"
    )


if __name__ == "__main__":
    main()
