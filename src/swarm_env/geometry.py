"""Geometric primitives for the 3D swarm environment.

This module is a deliberate port of ``Simulator.Algorithms.Helpers.Geometry``
from the Elixir Swarm Simulator, extended with altitude as a third coordinate.

The 2D primitives (``point_in_polygon``, ``segments_intersect``) keep the exact
edge conventions of the Elixir implementation so that a projected 3D scene
behaves identically to the original 2D simulation:

* ``point_in_polygon`` uses right-casting ray parity with a half-open ``y``
  range (``y1 <= py < y2``), so a point exactly on a horizontal edge is handled
  the same way as in Elixir.
* ``segments_intersect`` uses strict cross-product sign tests (``d1 * d2 < 0``),
  meaning touching or collinear segments are *not* reported as intersecting.

Altitude is introduced by extruding every structure polygon from the ground
(``z = 0``) up to its own ``height``. A drone collides with a structure only
while it is below that structure's roof, so flying over a building is legal.
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np

Point2D = tuple[float, float]
Point3D = tuple[float, float, float]

# Segments are clipped against a structure roof with a small tolerance so that
# a drone skimming exactly at roof height is treated as being above it.
EPSILON = 1e-9


# --- Primitives ------------------------------------------------------------


def clamp(value: float, low: float, high: float) -> float:
    """Clamp ``value`` into ``[low, high]``."""
    if value < low:
        return low
    if value > high:
        return high
    return value


def euclidean_distance(a: Sequence[float], b: Sequence[float]) -> float:
    """Euclidean distance between two points of equal dimension (2D or 3D)."""
    return math.sqrt(sum((float(bi) - float(ai)) ** 2 for ai, bi in zip(a, b)))


def horizontal_distance(a: Sequence[float], b: Sequence[float]) -> float:
    """Distance between two points ignoring altitude."""
    return math.hypot(float(b[0]) - float(a[0]), float(b[1]) - float(a[1]))


def point_in_polygon(point: Point2D, polygon: Sequence[Point2D]) -> bool:
    """Ray-casting point-in-polygon test.

    Mirrors ``Geometry.point_in_polygon?/2``: casts a ray to the right and
    counts edge crossings; an odd count means the point is inside. Degenerate
    polygons (fewer than three vertices) are never entered.
    """
    if len(polygon) < 3:
        return False

    px, py = point
    crossings = 0

    for (x1, y1), (x2, y2) in polygon_edges(polygon):
        y_in_range = (y1 <= py < y2) or (y2 <= py < y1)
        if not y_in_range:
            continue
        x_intersect = x1 + (py - y1) / (y2 - y1) * (x2 - x1)
        if px < x_intersect:
            crossings += 1

    return crossings % 2 == 1


def segments_intersect(p1: Point2D, p2: Point2D, p3: Point2D, p4: Point2D) -> bool:
    """Strict segment intersection test (touching endpoints do not count)."""
    d1 = _cross(p3, p4, p1)
    d2 = _cross(p3, p4, p2)
    d3 = _cross(p1, p2, p3)
    d4 = _cross(p1, p2, p4)
    return d1 * d2 < 0 and d3 * d4 < 0


def _cross(a: Point2D, b: Point2D, c: Point2D) -> float:
    """Signed area of the triangle ``a, b, c`` (twice), i.e. the 2D cross product."""
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def segment_intersects_polygon(
    p1: Point2D, p2: Point2D, polygon: Sequence[Point2D]
) -> bool:
    """Whether segment ``p1 -> p2`` crosses any edge of ``polygon``."""
    if len(polygon) < 3:
        return False
    return any(
        segments_intersect(p1, p2, e1, e2) for e1, e2 in polygon_edges(polygon)
    )


def polygon_edges(
    points: Sequence[Point2D],
) -> Iterable[tuple[Point2D, Point2D]]:
    """Yield the closing edges of a polygon as ``(vertex, next_vertex)`` pairs."""
    n = len(points)
    for i in range(n):
        yield points[i], points[(i + 1) % n]


def polygon_centroid(points: Sequence[Point2D]) -> Point2D:
    """Area-weighted centroid of a polygon, falling back to the vertex mean.

    The fallback covers degenerate polygons whose signed area is zero.
    """
    if len(points) < 3:
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        return (float(np.mean(xs)), float(np.mean(ys)))

    area2 = 0.0
    cx = 0.0
    cy = 0.0
    for (x1, y1), (x2, y2) in polygon_edges(points):
        cross = x1 * y2 - x2 * y1
        area2 += cross
        cx += (x1 + x2) * cross
        cy += (y1 + y2) * cross

    if abs(area2) < EPSILON:
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        return (float(np.mean(xs)), float(np.mean(ys)))

    return (cx / (3.0 * area2), cy / (3.0 * area2))


def polygon_bounds(points: Sequence[Point2D]) -> tuple[float, float, float, float]:
    """Axis-aligned bounding box of a polygon as ``(min_x, min_y, max_x, max_y)``."""
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return (min(xs), min(ys), max(xs), max(ys))


# --- Altitude-aware helpers ------------------------------------------------


def segment_below_height(
    p1: Point3D, p2: Point3D, height: float
) -> tuple[Point2D, Point2D] | None:
    """Clip segment ``p1 -> p2`` to the portion flown below ``height``.

    Returns the horizontal projection of that sub-segment, or ``None`` when the
    whole move happens at or above ``height`` (i.e. over the roof).

    ``height`` may be ``math.inf`` for structures that block every altitude.
    """
    z1, z2 = float(p1[2]), float(p2[2])

    if z1 >= height and z2 >= height:
        return None
    if z1 < height and z2 < height:
        return ((p1[0], p1[1]), (p2[0], p2[1]))

    # The segment crosses the roof plane exactly once; keep the lower part.
    t = (height - z1) / (z2 - z1)
    t = clamp(t, 0.0, 1.0)
    cross_x = p1[0] + t * (p2[0] - p1[0])
    cross_y = p1[1] + t * (p2[1] - p1[1])

    if z1 < height:
        return ((p1[0], p1[1]), (cross_x, cross_y))
    return ((cross_x, cross_y), (p2[0], p2[1]))


def inside_structure(point: Point3D, structures: Sequence) -> bool:
    """Whether a 3D point lies inside the volume of any structure."""
    x, y, z = float(point[0]), float(point[1]), float(point[2])
    for structure in structures:
        if z >= structure.height:
            continue
        if point_in_polygon((x, y), structure.points):
            return True
    return False


def path_collides(from_point: Point3D, to_point: Point3D, structures: Sequence) -> bool:
    """Whether moving ``from_point -> to_point`` hits any structure volume.

    A move is blocked when the destination lands inside a structure, or when the
    part of the path flown below that structure's roof crosses one of its walls.
    This is the 3D generalisation of ``Geometry.path_collides?/3``: with
    ``height = inf`` for every structure it reduces exactly to the 2D rule.
    """
    if not structures:
        return False

    for structure in structures:
        clipped = segment_below_height(from_point, to_point, structure.height)
        if clipped is None:
            continue

        low, high = clipped
        if point_in_polygon(high, structure.points):
            return True
        if point_in_polygon(low, structure.points):
            return True
        if segment_intersects_polygon(low, high, structure.points):
            return True

    return False


def structure_height_at(point: Point2D, structures: Sequence) -> float:
    """Tallest structure roof covering ``point``; ``0.0`` when the ground is open."""
    tallest = 0.0
    for structure in structures:
        if structure.height > tallest and point_in_polygon(point, structure.points):
            tallest = structure.height
    return tallest


def step_toward(
    position: Sequence[float],
    target: Sequence[float],
    step_size: float,
) -> np.ndarray:
    """One step of length ``step_size`` from ``position`` toward ``target``.

    Returns ``target`` itself when it is already within one step. Unlike the
    Elixir helper this does not clamp to the map: bounds are the caller's
    concern (see :meth:`swarm_env.maps.base.MapParams.clamp_position`).
    """
    pos = np.asarray(position, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)
    delta = tgt - pos
    distance = float(np.linalg.norm(delta))

    if distance <= step_size or distance < EPSILON:
        return tgt.copy()
    return pos + delta / distance * step_size


def swept_min_distances(start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """Closest approach between every pair of points moving in straight lines.

    Point ``i`` travels from ``start[i]`` to ``end[i]`` over one tick at constant
    velocity. The result is the ``(n, n)`` matrix of the minimum distance each
    pair reaches during that tick, with ``inf`` on the diagonal. Testing the
    whole motion, not just the end positions, is what stops two fast drones from
    passing through each other between ticks.
    """
    start = np.asarray(start, dtype=np.float64)
    end = np.asarray(end, dtype=np.float64)

    relative_start = start[:, None, :] - start[None, :, :]
    relative_motion = (end - start)[:, None, :] - (end - start)[None, :, :]

    speed_sq = np.einsum("ijk,ijk->ij", relative_motion, relative_motion)
    approach = -np.einsum("ijk,ijk->ij", relative_start, relative_motion)
    t = np.clip(
        np.divide(approach, speed_sq, out=np.zeros_like(speed_sq), where=speed_sq > EPSILON),
        0.0,
        1.0,
    )

    closest = relative_start + t[..., None] * relative_motion
    distances = np.linalg.norm(closest, axis=-1)
    np.fill_diagonal(distances, np.inf)
    return distances

