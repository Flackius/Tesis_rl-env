"""Registry of simulation maps.

Mirrors ``Simulator.Maps``: maps are looked up by their string name and an
unknown name falls back to ``"clean"`` with a warning.
"""

from __future__ import annotations

import warnings
from typing import Callable

from swarm_env.maps import impl
from swarm_env.maps.base import INFINITE_HEIGHT, MapParams, Structure

MAP_BUILDERS: dict[str, Callable[[], MapParams]] = {
    "clean": impl.clean_map,
    "city": impl.city_map,
    "big_clean": impl.big_clean_map,
    "square_obstacle": impl.square_obstacle_map,
    "maze_corridors": impl.maze_corridors_map,
    "indoor_rooms": impl.indoor_rooms_map,
    "scattered_islands": impl.scattered_islands_map,
}

DEFAULT_MAP = "clean"


def get_map(name: str | MapParams) -> MapParams:
    """Build the map registered under ``name``.

    Passing a :class:`MapParams` returns it unchanged, so callers can hand the
    environment either a registry name or a custom map.
    """
    if isinstance(name, MapParams):
        return name

    builder = MAP_BUILDERS.get(name)
    if builder is None:
        warnings.warn(
            f"unknown map {name!r}, falling back to {DEFAULT_MAP!r}",
            RuntimeWarning,
            stacklevel=2,
        )
        builder = MAP_BUILDERS[DEFAULT_MAP]
    return builder()


def available_maps() -> list[str]:
    """Names of every registered map."""
    return list(MAP_BUILDERS)


__all__ = [
    "INFINITE_HEIGHT",
    "MAP_BUILDERS",
    "MapParams",
    "Structure",
    "available_maps",
    "get_map",
]
