"""Gymnasium environment for one drone of the swarm.

``SwarmPatrolEnv`` exposes a single drone (index 0) through the standard
Gymnasium API, while the rest of the swarm flies a classical baseline policy.
It is the right entry point for debugging, for API compliance checks, and for
the "one learner against a classical swarm" comparison.

Training uses :class:`swarm_env.vec_env.SwarmPatrolVecEnv` instead, where every
drone is a sub-environment of a single shared world and one policy is learned
for all of them.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from swarm_env.baselines import BaselinePolicy, get_baseline
from swarm_env.observations import ObservationBuilder, ObservationSpec
from swarm_env.world import SwarmConfig, SwarmWorld


def make_action_space() -> spaces.Box:
    """Velocity command in ``[-1, 1]^3``, scaled by the world's step size."""
    return spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)


def make_observation_space(size: int) -> spaces.Box:
    """Flat, normalised observation vector."""
    return spaces.Box(low=-1.0, high=1.0, shape=(size,), dtype=np.float32)


def build_world(
    config: SwarmConfig | None = None, **overrides: Any
) -> SwarmWorld:
    """Build a world from a config plus keyword overrides.

    Lets ``gymnasium.make`` stay ergonomic::

        gym.make("SwarmPatrol3D-v0", map="city", n_drones=6)
    """
    base = config or SwarmConfig()
    if overrides:
        base = base.with_(**overrides)
    return SwarmWorld(base)


class SwarmPatrolEnv(gym.Env):
    """Patrol a 3D map with one learning drone and a classical companion swarm.

    Args:
        config: scenario definition; defaults to :class:`SwarmConfig`.
        observation_spec: shape of the observation vector.
        companion_policy: baseline flown by drones ``1..n-1``; either a
            registered name (see :func:`swarm_env.baselines.available_baselines`)
            or a :class:`~swarm_env.baselines.BaselinePolicy` instance. Ignored
            when the swarm has a single drone.
        render_mode: ``"human"``, ``"rgb_array"`` or ``None``.
        **overrides: fields of :class:`SwarmConfig` to override.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 20}

    def __init__(
        self,
        config: SwarmConfig | None = None,
        observation_spec: ObservationSpec | None = None,
        companion_policy: str | BaselinePolicy = "heatmap_walk",
        render_mode: str | None = None,
        **overrides: Any,
    ) -> None:
        super().__init__()

        self.world = build_world(config, **overrides)
        self.observations = ObservationBuilder(self.world, observation_spec)

        self.observation_space = make_observation_space(self.observations.size)
        self.action_space = make_action_space()

        self.companion: BaselinePolicy | None = None
        if self.world.n_drones > 1:
            self.companion = (
                companion_policy
                if isinstance(companion_policy, BaselinePolicy)
                else get_baseline(companion_policy)
            )
        self._companion_indices = np.arange(1, self.world.n_drones, dtype=np.int64)

        self.render_mode = render_mode
        self._renderer = None

    # --- Gymnasium API ----------------------------------------------------

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        self.world.reset(seed=seed)
        if self.companion is not None:
            self.companion.reset(self.world, seed=seed)

        info = self.world.metrics()
        info["drone_index"] = 0
        return self.observations.build(0), info

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        actions = np.zeros((self.world.n_drones, 3), dtype=np.float64)
        actions[0] = np.asarray(action, dtype=np.float64).reshape(3)

        if self.companion is not None and self._companion_indices.size:
            actions[1:] = self.companion.act(self.world, self._companion_indices)

        rewards, info = self.world.step(actions)

        info["drone_index"] = 0
        info["swarm_reward"] = float(rewards.sum())
        info["blocked"] = bool(self.world.blocked[0])
        info["drone_blocked"] = bool(self.world.drone_blocked[0])

        observation = self.observations.build(0)
        truncated = self.world.truncated
        # A patrol has no goal state: episodes end on the time limit only.
        return observation, float(rewards[0]), False, truncated, info

    def render(self):
        if self.render_mode is None:
            return None
        return self._render_frame(self.render_mode)

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    # --- Rendering --------------------------------------------------------

    def _render_frame(self, mode: str):
        from swarm_env.render import WorldRenderer

        if self._renderer is None:
            self._renderer = WorldRenderer(self.world)
        return self._renderer.draw(mode)

    # --- Convenience ------------------------------------------------------

    @property
    def config(self) -> SwarmConfig:
        return self.world.config

    def observation_layout(self) -> str:
        """Human-readable description of the observation vector."""
        return self.observations.describe_layout()
