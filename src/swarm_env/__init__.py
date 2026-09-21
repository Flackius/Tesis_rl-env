"""3D Gymnasium environment for drone swarm patrol.

Replicates the semantics of FLAGlab's Elixir Swarm Simulator — point agents,
parameterizable maps, local-information-only algorithms — with altitude as a
third coordinate, and turns it into a patrol task for PPO.

Quick start::

    import gymnasium as gym
    import swarm_env  # registers the environment ids

    env = gym.make("SwarmPatrol3D-v0", map="city", n_drones=4)

For training, use the vectorised form where every drone is a sub-environment of
one shared world::

    from swarm_env.vec_env import SwarmPatrolVecEnv

    venv = SwarmPatrolVecEnv(map="city", n_drones=4)
"""

from __future__ import annotations

import os

# On Windows, Anaconda's MKL-linked numpy and the PyTorch wheel each bring their
# own OpenMP runtime (libomp.dll / libiomp5md.dll). If torch loads first and a
# later BLAS call wakes MKL's threads — matplotlib's 3D projection is enough —
# the process aborts with "OMP: Error #15". Pinning MKL to its sequential layer
# avoids loading the second runtime at all; the arrays here are far too small
# for BLAS threading to matter. MKL reads this when numpy is first imported, so
# it only helps if nothing imported numpy before this package.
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

# The environment truncates itself at ``SwarmConfig.max_ticks``, so no
# TimeLimit wrapper is layered on top.
register(
    id=ENV_ID,
    entry_point="swarm_env.env:SwarmPatrolEnv",
    max_episode_steps=None,
    disable_env_checker=False,
)


def __getattr__(name: str) -> Any:
    """Expose the SB3 vectorised env lazily, so SB3 stays an optional extra."""
    if name in {"SwarmPatrolVecEnv", "make_swarm_vec_env"}:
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
    "make_swarm_vec_env",
]
