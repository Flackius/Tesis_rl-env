"""3D drone swarm patrol environment, based on FLAGlab's Elixir Swarm Simulator.

    import gymnasium as gym
    import swarm_env  # registers "SwarmPatrol3D-v0"

    env = gym.make("SwarmPatrol3D-v0", map="city", n_drones=4)

For training use ``swarm_env.vec_env.SwarmPatrolVecEnv``, where every drone is a
sub-environment of the same world.
"""

from __future__ import annotations

import os

# Windows + Anaconda: numpy (MKL) and torch ship different OpenMP runtimes, and
# loading both aborts with "OMP: Error #15". Keeping MKL single-threaded avoids
# the second one; our arrays are too small for threading to matter. It only
# works if numpy has not been imported yet, so scripts set it too.
os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

from typing import Any  # noqa: E402

from gymnasium.envs.registration import register  # noqa: E402

from swarm_env.coverage import CoverageGrid, SensorSpec  # noqa: E402
from swarm_env.env import SwarmPatrolEnv  # noqa: E402
from swarm_env.maps import MapParams, Structure, available_maps, get_map  # noqa: E402
from swarm_env.observations import ObservationBuilder, ObservationSpec  # noqa: E402
from swarm_env.world import RewardWeights, SwarmConfig, SwarmWorld  # noqa: E402

__version__ = "0.1.0"

ENV_ID = "SwarmPatrol3D-v0"

# The env truncates itself at SwarmConfig.max_ticks, so no TimeLimit wrapper.
register(
    id=ENV_ID,
    entry_point="swarm_env.env:SwarmPatrolEnv",
    max_episode_steps=None,
    disable_env_checker=False,
)


def __getattr__(name: str) -> Any:
    """Expose the SB3 vectorised env lazily, so SB3 stays an optional extra."""
    if name == "SwarmPatrolVecEnv":
        from swarm_env import vec_env

        return getattr(vec_env, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ENV_ID",
    "CoverageGrid",
    "MapParams",
    "ObservationBuilder",
    "ObservationSpec",
    "RewardWeights",
    "SensorSpec",
    "Structure",
    "SwarmConfig",
    "SwarmPatrolEnv",
    "SwarmPatrolVecEnv",
    "SwarmWorld",
    "available_maps",
    "get_map",
]
