"""Geometry helpers, ported from ``Simulator.Algorithms.Helpers.Geometry``.

The 2D tests keep the edge conventions of the Elixir code, so a 3D scene seen
from above behaves like the original: ``point_in_polygon`` uses a half-open
``y1 <= py < y2`` check, and ``segments_intersect`` does not count segments that
only touch.

Altitude: every structure is its polygon extruded from the ground up to its
``height``. A drone only collides with the part of a building below the roof.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

Point2D = tuple[float, float]
Point3D = tuple[float, float, float]

# Guards divisions by (nearly) zero lengths and areas.
EPSILON = 1e-9


def clamp(value: float, low: float, high: float) -> float:
    if value < low:
        return low
    if value > high:
        return high
    return value


def point_in_polygon(point: Point2D, polygon: Sequence[Point2D]) -> bool:
    """Ray casting: count edge crossings to the right of the point.

    Same as ``Geometry.point_in_polygon?/2``. Polygons with fewer than three
    vertices contain nothing.
    """
    if len(polygon) < 3:
        return False

    px, py = point
    crossings = 0

    for (x1, y1), (x2, y2) in polygon_edges(polygon):
        if not ((y1 <= py < y2) or (y2 <= py < y1)):
            continue
        x_intersect = x1 + (py - y1) / (y2 - y1) * (x2 - x1)
        if px < x_intersect:
            crossings += 1

    return crossings % 2 == 1


def segments_intersect(p1: Point2D, p2: Point2D, p3: Point2D, p4: Point2D) -> bool:
    """Proper intersection only; touching at an endpoint does not count."""
    d1 = _cross(p3, p4, p1)
    d2 = _cross(p3, p4, p2)
    d3 = _cross(p1, p2, p3)
    d4 = _cross(p1, p2, p4)
    return d1 * d2 < 0 and d3 * d4 < 0


def _cross(a: Point2D, b: Point2D, c: Point2D) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def segment_intersects_polygon(p1: Point2D, p2: Point2D, polygon: Sequence[Point2D]) -> bool:
    if len(polygon) < 3:
        return False
    return any(segments_intersect(p1, p2, e1, e2) for e1, e2 in polygon_edges(polygon))


def polygon_edges(points: Sequence[Point2D]) -> Iterable[tuple[Point2D, Point2D]]:
    """Consecutive vertex pairs, including the closing edge."""
    n = len(points)
    for i in range(n):
        yield points[i], points[(i + 1) % n]


def polygon_centroid(points: Sequence[Point2D]) -> Point2D:
    """Area-weighted centroid; the plain vertex mean for degenerate polygons."""
    area2 = cx = cy = 0.0
    if len(points) >= 3:
        for (x1, y1), (x2, y2) in polygon_edges(points):
            cross = x1 * y2 - x2 * y1
            area2 += cross
            cx += (x1 + x2) * cross
            cy += (y1 + y2) * cross

    if abs(area2) < EPSILON:
        xs, ys = zip(*points)
        return (float(np.mean(xs)), float(np.mean(ys)))
    return (cx / (3.0 * area2), cy / (3.0 * area2))


def polygon_bounds(points: Sequence[Point2D]) -> tuple[float, float, float, float]:
    """``(min_x, min_y, max_x, max_y)``."""
    xs, ys = zip(*points)
    return (min(xs), min(ys), max(xs), max(ys))


# --- 3D -------------------------------------------------------------------


def segment_below_height(
    p1: Point3D, p2: Point3D, height: float
) -> tuple[Point2D, Point2D] | None:
    """The part of ``p1 -> p2`` flown below ``height``, projected to 2D.

    ``None`` if the whole move is at or above the roof. ``height`` can be
    ``math.inf`` (a wall that blocks at any altitude).
    """
    z1, z2 = float(p1[2]), float(p2[2])

    if z1 >= height and z2 >= height:
        return None
    if z1 < height and z2 < height:
        return ((p1[0], p1[1]), (p2[0], p2[1]))

    # Crosses the roof plane once: keep the part below it.
    t = clamp((height - z1) / (z2 - z1), 0.0, 1.0)
    cross_x = p1[0] + t * (p2[0] - p1[0])
    cross_y = p1[1] + t * (p2[1] - p1[1])

    if z1 < height:
        return ((p1[0], p1[1]), (cross_x, cross_y))
    return ((cross_x, cross_y), (p2[0], p2[1]))


def inside_structure(point: Point3D, structures: Sequence) -> bool:
    x, y, z = float(point[0]), float(point[1]), float(point[2])
    return any(
        z < structure.height and point_in_polygon((x, y), structure.points)
        for structure in structures
    )


def path_collides(from_point: Point3D, to_point: Point3D, structures: Sequence) -> bool:
    """3D version of ``Geometry.path_collides?/3``.

    For each structure, take the part of the move below its roof and apply the
    2D rule: blocked if an end of it is inside the footprint or it crosses a
    wall. With every height set to ``inf`` this is exactly the Elixir rule.
    """
    for structure in structures:
        clipped = segment_below_height(from_point, to_point, structure.height)
        if clipped is None:
            continue

        low, high = clipped
        if (
            point_in_polygon(high, structure.points)
            or point_in_polygon(low, structure.points)
            or segment_intersects_polygon(low, high, structure.points)
        ):
            return True

    return False


def swept_min_distances(start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """Closest distance each pair of points reaches while moving in a straight line.

    Point ``i`` goes from ``start[i]`` to ``end[i]`` during the tick. Returns an
    ``(n, n)`` matrix with ``inf`` on the diagonal. Checking the whole motion
    (not just where the points end up) catches two drones crossing each other.
    """
    start = np.asarray(start, dtype=np.float64)
    end = np.asarray(end, dtype=np.float64)

    rel_start = start[:, None, :] - start[None, :, :]
    rel_motion = (end - start)[:, None, :] - (end - start)[None, :, :]

    speed_sq = np.einsum("ijk,ijk->ij", rel_motion, rel_motion)
    approach = -np.einsum("ijk,ijk->ij", rel_start, rel_motion)
    t = np.clip(
        np.divide(approach, speed_sq, out=np.zeros_like(speed_sq), where=speed_sq > EPSILON),
        0.0,
        1.0,
    )

    closest = rel_start + t[..., None] * rel_motion
    distances = np.linalg.norm(closest, axis=-1)
    np.fill_diagonal(distances, np.inf)
    return distances
