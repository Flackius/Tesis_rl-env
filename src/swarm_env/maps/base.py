"""Map definitions for the 3D swarm environment.

Ported from ``Simulator.Maps.MapParams`` in the Elixir Swarm Simulator and
extended with altitude:

* ``width`` / ``height`` keep their Elixir meaning — the ``x`` and ``y`` extent
  of the map in simulator units (pixels in the original web view).
* ``ceiling`` is the new ``z`` extent: the maximum altitude a drone may reach.
* every :class:`Structure` is a prism extruded from the ground (``z = 0``) up to
  its own ``height``. A structure with ``height = inf`` blocks at every
  altitude, which reproduces the original 2D behaviour exactly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Sequence

import numpy as np

from swarm_env import geometry
from swarm_env.geometry import Point2D

# Structures that reach this high are treated as blocking every altitude.
INFINITE_HEIGHT = math.inf


@dataclass(frozen=True)
class Structure:
    """A building/wall: a 2D polygon extruded from the ground to ``height``."""

    id: int
    points: tuple[Point2D, ...]
    height: float = INFINITE_HEIGHT

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "points", tuple((float(x), float(y)) for x, y in self.points)
        )
        object.__setattr__(self, "height", float(self.height))

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """Axis-aligned footprint as ``(min_x, min_y, max_x, max_y)``."""
        return geometry.polygon_bounds(self.points)

    @property
    def centroid(self) -> Point2D:
        return geometry.polygon_centroid(self.points)


@dataclass(frozen=True)
class MapParams:
    """Spatial definition of a simulation map.

    Attributes:
        name: registry key of the map.
        width: extent along ``x``.
        height: extent along ``y`` (kept from the Elixir naming).
        ceiling: maximum altitude along ``z``.
        spawn_point: shared spawn position ``(x, y, z)`` for every drone,
            matching the Elixir simulator where all agents start together.
        structures: extruded obstacles.
        min_altitude: lowest altitude a drone may fly at (``0`` = ground level).
    """

    name: str
    width: float
    height: float
    ceiling: float
    spawn_point: tuple[float, float, float]
    structures: tuple[Structure, ...] = field(default_factory=tuple)
    min_altitude: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "width", float(self.width))
        object.__setattr__(self, "height", float(self.height))
        object.__setattr__(self, "ceiling", float(self.ceiling))
        object.__setattr__(self, "min_altitude", float(self.min_altitude))
        object.__setattr__(
            self, "spawn_point", tuple(float(v) for v in self.spawn_point)
        )
        object.__setattr__(self, "structures", tuple(self.structures))

        if len(self.spawn_point) != 3:
            raise ValueError("spawn_point must be a 3-tuple (x, y, z)")
        if self.min_altitude > self.ceiling:
            raise ValueError("min_altitude cannot exceed ceiling")

    # --- Geometry helpers -------------------------------------------------

    @property
    def low(self) -> np.ndarray:
        """Lower corner of the flyable box."""
        return np.array([0.0, 0.0, self.min_altitude], dtype=np.float64)

    @property
    def high(self) -> np.ndarray:
        """Upper corner of the flyable box."""
        return np.array([self.width, self.height, self.ceiling], dtype=np.float64)

    @property
    def extent(self) -> np.ndarray:
        """Size of the flyable box along each axis."""
        return self.high - self.low

    def clamp_position(self, position: Sequence[float]) -> np.ndarray:
        """Clamp a position into the flyable box, as the Elixir sim does in 2D."""
        return np.clip(
            np.asarray(position, dtype=np.float64), self.low, self.high
        )

    def is_blocked(self, position: Sequence[float]) -> bool:
        """Whether a point lies inside a structure volume."""
        return geometry.inside_structure(
            (float(position[0]), float(position[1]), float(position[2])),
            self.structures,
        )

    def path_collides(
        self, from_point: Sequence[float], to_point: Sequence[float]
    ) -> bool:
        """Whether a straight move between two points hits a structure."""
        return geometry.path_collides(
            (float(from_point[0]), float(from_point[1]), float(from_point[2])),
            (float(to_point[0]), float(to_point[1]), float(to_point[2])),
            self.structures,
        )

    def ground_obstacle_height(self, x: float, y: float) -> float:
        """Tallest roof above ``(x, y)``; ``0`` where the ground is open."""
        return geometry.structure_height_at((float(x), float(y)), self.structures)

    def random_open_point(
        self,
        rng: np.random.Generator,
        fallback: Sequence[float] | None = None,
        max_attempts: int = 50,
        altitude: float | None = None,
    ) -> np.ndarray:
        """Sample a random position that is not inside a structure.

        Mirrors ``Geometry.random_open_point/3``: after ``max_attempts`` failed
        draws it gives up and returns ``fallback`` (the map centre by default).

        When ``altitude`` is given every draw uses it; otherwise the altitude is
        sampled uniformly in ``[min_altitude, ceiling]``.
        """
        if fallback is None:
            fallback = (self.width / 2.0, self.height / 2.0, self.ceiling / 2.0)

        for _ in range(max_attempts):
            z = (
                float(altitude)
                if altitude is not None
                else float(rng.uniform(self.min_altitude, self.ceiling))
            )
            candidate = np.array(
                [
                    float(rng.uniform(0.0, self.width)),
                    float(rng.uniform(0.0, self.height)),
                    z,
                ],
                dtype=np.float64,
            )
            if not self.is_blocked(candidate):
                return candidate

        return self.clamp_position(fallback)

    def with_heights(self, heights: Sequence[float]) -> "MapParams":
        """Same map with new roof heights, one per structure, in order."""
        if len(heights) != len(self.structures):
            raise ValueError(
                f"expected {len(self.structures)} heights, got {len(heights)}"
            )
        structures = tuple(
            replace(structure, height=float(height))
            for structure, height in zip(self.structures, heights)
        )
        return replace(self, structures=structures)

    # --- Introspection ----------------------------------------------------

    @property
    def has_finite_structures(self) -> bool:
        """Whether any structure can be flown over."""
        return any(math.isfinite(s.height) for s in self.structures)

    def describe(self) -> str:
        tallest = max((s.height for s in self.structures), default=0.0)
        return (
            f"{self.name}: {self.width:.0f}x{self.height:.0f}x{self.ceiling:.0f}, "
            f"{len(self.structures)} structures, tallest={tallest:.0f}, "
            f"spawn={tuple(round(v, 1) for v in self.spawn_point)}"
        )
