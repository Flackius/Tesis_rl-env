"""A common interface to fly the whole swarm with a baseline or a trained model.

    actor = make_actor(world, "heatmap_walk", seed=0)
    actor = make_actor(world, "ppo", model_path="runs/<run>/model.zip")

    world.reset(seed=0)
    actor.reset(seed=0)
    while not world.truncated:
        world.step(actor(world))

Also saves and loads the ``config.json`` that ``train_ppo.py`` writes next to
each model, so a model can be replayed in the scenario it was trained on.
"""

from __future__ import annotations

import json
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any

import numpy as np

from swarm_env.anomalies import AnomalyConfig
from swarm_env.baselines import get_baseline
from swarm_env.coverage import SensorSpec
from swarm_env.observations import ObservationBuilder
from swarm_env.world import RewardWeights, SwarmConfig, SwarmWorld

MODEL_POLICY = "ppo"


def _numpy1_load_overrides(observation_size: int) -> dict[str, Any]:
    """What to rebuild instead of unpickling when NumPy 1 loads a NumPy 2 model.

    SB3 pickles the spaces (with their random generator) and the last rollout
    into the model file, and NumPy 2 pickles cannot be read by NumPy 1. None of
    that is needed to act, so it is rebuilt here; the network weights are plain
    tensors and load either way. Under NumPy 2 this returns nothing.
    """
    import importlib.util

    if importlib.util.find_spec("numpy._core") is not None:
        return {}
    from swarm_env.env import make_action_space, make_observation_space

    return {
        "observation_space": make_observation_space(observation_size),
        "action_space": make_action_space(),
        "_last_obs": None,
        "_last_episode_starts": None,
        "_last_original_obs": None,
        "ep_info_buffer": None,
        "ep_success_buffer": None,
    }


class BaselineActor:
    """Every drone flies the same classical policy."""

    def __init__(self, world: SwarmWorld, name: str, seed: int | None = None) -> None:
        self.name = name
        self.world = world
        self.policy = get_baseline(name)
        self.indices = np.arange(world.n_drones, dtype=np.int64)
        self.reset(seed)

    def reset(self, seed: int | None = None) -> None:
        """Clear per-episode state, e.g. the targets of ``aim_random_walk``."""
        self.policy.reset(self.world, seed=seed)

    def __call__(self, world: SwarmWorld) -> np.ndarray:
        return self.policy.act(world, self.indices)


class ModelActor:
    """Every drone runs the same trained Stable-Baselines3 policy.

    Observations are built for the world passed at construction, so the actor
    must be called with that same world.
    """

    name = MODEL_POLICY

    def __init__(
        self, world: SwarmWorld, model_path: str | Path, deterministic: bool = True
    ) -> None:
        from stable_baselines3 import PPO

        self.world = world
        self.model_path = Path(model_path)
        self.deterministic = deterministic
        self.observations = ObservationBuilder(world)
        self.model = PPO.load(
            self.model_path,
            device="cpu",
            custom_objects=_numpy1_load_overrides(self.observations.size),
        )

        expected = int(np.prod(self.model.observation_space.shape))
        if expected != self.observations.size:
            raise ValueError(
                f"{self.model_path} expects {expected} observation values but "
                f"this scenario produces {self.observations.size}"
            )

    def reset(self, seed: int | None = None) -> None:
        """The policy is stateless between episodes."""

    def __call__(self, world: SwarmWorld) -> np.ndarray:
        actions, _ = self.model.predict(
            self.observations.build_all(), deterministic=self.deterministic
        )
        return np.asarray(actions, dtype=np.float64)


def make_actor(
    world: SwarmWorld,
    policy: str,
    model_path: str | Path | None = None,
    seed: int | None = None,
    deterministic: bool = True,
) -> BaselineActor | ModelActor:
    """Build an actor for a baseline name, or for ``"ppo"`` plus a model path."""
    if policy == MODEL_POLICY:
        if model_path is None:
            raise ValueError("policy 'ppo' needs a model_path")
        return ModelActor(world, model_path, deterministic=deterministic)
    return BaselineActor(world, policy, seed=seed)


# --- Scenario round-trip ---------------------------------------------------


def config_to_dict(config: SwarmConfig) -> dict[str, Any]:
    """Serialise a config to plain JSON types, keeping the map as its name."""
    data = asdict(config)
    data["map"] = config.map if isinstance(config.map, str) else config.map.name
    return data


def config_from_dict(data: dict[str, Any]) -> SwarmConfig:
    """Inverse of :func:`config_to_dict`; unknown keys are ignored.

    Runs saved before anomalies existed have no ``anomalies`` key and load with
    them off, which keeps their observation size. Runs saved before handoffs
    existed load with ``handoff`` off, the rule they were trained with. Runs
    saved before the handoff confirmation and the keep / release reward terms
    load without them, so old models are replayed under their own rules.
    """
    known = {f.name for f in fields(SwarmConfig)}
    values = {key: value for key, value in data.items() if key in known}
    values.setdefault("anomalies", None)
    if isinstance(values["anomalies"], dict):
        values["anomalies"] = {"handoff": False, "handoff_confirm": 0, **values["anomalies"]}
    if isinstance(values.get("rewards"), dict):
        values["rewards"] = {"anomaly_keep": 0.0, "anomaly_release": 0.0, **values["rewards"]}

    for key, cls in (
        ("sensor", SensorSpec),
        ("rewards", RewardWeights),
        ("anomalies", AnomalyConfig),
    ):
        if isinstance(values.get(key), dict):
            accepted = {f.name for f in fields(cls)}
            values[key] = cls(**{k: v for k, v in values[key].items() if k in accepted})
    return SwarmConfig(**values)


def run_config_path(model_path: str | Path) -> Path:
    """Where ``train_ppo.py`` stores the scenario of a model."""
    return Path(model_path).with_name("config.json")


def load_run_config(model_path: str | Path) -> SwarmConfig | None:
    """Scenario a model was trained on, or ``None`` if it was not recorded."""
    path = run_config_path(model_path)
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    swarm = payload.get("swarm")
    return config_from_dict(swarm) if isinstance(swarm, dict) else None
