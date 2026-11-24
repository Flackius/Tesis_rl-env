"""SB3 vectorised env where each drone is one sub-environment.

All drones live in the same world and one tick moves them all. PPO sees
``n_drones`` parallel environments and trains one shared network on all of them,
each drone with its own observation and reward. This keeps the swarm size out of
the network shape (a policy trained with 4 drones can fly 10), and the exported
model maps one drone's observation to that drone's action, which is what a
per-agent algorithm in Elixir needs.

Episodes only end by time limit, and the whole world resets at once.
"""

from __future__ import annotations

from typing import Any, Callable, Iterable, Sequence

import numpy as np
from stable_baselines3.common.vec_env.base_vec_env import VecEnv, VecEnvIndices

from swarm_env.env import make_action_space, make_observation_space
from swarm_env.observations import ObservationBuilder, ObservationSpec
from swarm_env.world import SwarmConfig, SwarmWorld


class SwarmPatrolVecEnv(VecEnv):
    """A shared 3D patrol world exposed to SB3 as ``n_drones`` environments.

    Args:
        config: scenario definition; defaults to :class:`SwarmConfig`.
        observation_spec: shape of the observation vector.
        render_mode: ``"rgb_array"`` to make :meth:`render` return frames.
        seed: seed applied on the first reset.
        **overrides: fields of :class:`SwarmConfig` to override.
    """

    def __init__(
        self,
        config: SwarmConfig | None = None,
        observation_spec: ObservationSpec | None = None,
        render_mode: str | None = None,
        seed: int | None = None,
        **overrides: Any,
    ) -> None:
        base = config or SwarmConfig()
        if overrides:
            base = base.with_(**overrides)

        self.world = SwarmWorld(base)
        self.observations = ObservationBuilder(self.world, observation_spec)
        # Set before super().__init__: VecEnv reads it through get_attr.
        self.render_mode = render_mode
        self._renderer = None
        self._actions: np.ndarray | None = None
        self._next_seed = seed
        self._episode_returns = np.zeros(self.world.n_drones, dtype=np.float64)

        super().__init__(
            num_envs=self.world.n_drones,
            observation_space=make_observation_space(self.observations.size),
            action_space=make_action_space(),
        )

    # --- VecEnv API -------------------------------------------------------

    def reset(self) -> np.ndarray:
        seed = self._next_seed
        self._next_seed = None
        self.world.reset(seed=seed)
        self._episode_returns.fill(0.0)

        metrics = self.world.metrics()
        self.reset_infos = [
            dict(metrics, drone_index=i) for i in range(self.num_envs)
        ]
        return self.observations.build_all()

    def step_async(self, actions: np.ndarray) -> None:
        self._actions = np.asarray(actions, dtype=np.float64)

    def step_wait(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        if self._actions is None:
            raise RuntimeError("step_wait called before step_async")

        rewards, metrics = self.world.step(self._actions)
        self._actions = None
        self._episode_returns += rewards

        observations = self.observations.build_all()
        truncated = self.world.truncated
        dones = np.full(self.num_envs, truncated, dtype=bool)
        anomaly_summary = (
            self.world.anomalies.summary() if truncated and self.world.anomalies is not None else {}
        )

        infos: list[dict[str, Any]] = []
        for i in range(self.num_envs):
            info = dict(metrics)
            info["drone_index"] = i
            info["blocked"] = bool(self.world.blocked[i])
            info["drone_blocked"] = bool(self.world.drone_blocked[i])
            if truncated:
                # SB3 bootstraps the value function from these two keys.
                info["TimeLimit.truncated"] = True
                info["terminal_observation"] = observations[i]
                info["episode"] = {
                    "r": float(self._episode_returns[i]),
                    "l": int(self.world.config.max_ticks),
                    "mean_idleness": metrics["mean_idleness"],
                    "coverage_fraction": metrics["coverage_fraction"],
                    "claimed_fraction": metrics["claimed_fraction"],
                    **anomaly_summary,
                }
            infos.append(info)

        if truncated:
            observations = self.reset()

        return observations, rewards.astype(np.float32), dones, infos

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def seed(self, seed: int | None = None) -> Sequence[int | None]:
        """Queue a seed for the next reset (Gymnasium semantics)."""
        self._next_seed = seed
        return [seed] * self.num_envs

    # --- Attribute plumbing ----------------------------------------------

    def get_attr(self, attr_name: str, indices: VecEnvIndices = None) -> list[Any]:
        value = getattr(self, attr_name)
        return [value for _ in self._indices(indices)]

    def set_attr(self, attr_name: str, value: Any, indices: VecEnvIndices = None) -> None:
        # Sub-environments share one world, so an attribute is set once.
        setattr(self, attr_name, value)

    def env_method(
        self,
        method_name: str,
        *method_args: Any,
        indices: VecEnvIndices = None,
        **method_kwargs: Any,
    ) -> list[Any]:
        method: Callable[..., Any] = getattr(self, method_name)
        return [
            method(*method_args, **method_kwargs) for _ in self._indices(indices)
        ]

    def env_is_wrapped(self, wrapper_class: type, indices: VecEnvIndices = None) -> list[bool]:
        return [False for _ in self._indices(indices)]

    def _indices(self, indices: VecEnvIndices) -> Iterable[int]:
        return self._get_indices(indices)

    # --- Rendering --------------------------------------------------------

    def get_images(self) -> Sequence[np.ndarray | None]:
        """One frame of the shared world, repeated for every sub-environment."""
        frame = self._render_frame()
        return [frame for _ in range(self.num_envs)]

    def _render_frame(self) -> np.ndarray | None:
        from swarm_env.render import WorldRenderer

        if self._renderer is None:
            self._renderer = WorldRenderer(self.world)
        return self._renderer.draw("rgb_array")

    # --- Convenience ------------------------------------------------------

    @property
    def config(self) -> SwarmConfig:
        return self.world.config

    def metrics(self) -> dict[str, Any]:
        """Current patrol metrics of the shared world."""
        return self.world.metrics()

