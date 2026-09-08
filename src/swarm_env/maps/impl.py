"""The seven maps of the Elixir Swarm Simulator, lifted into 3D.

Footprints (``width``, ``height``, ``spawn_point`` and every polygon) are copied
verbatim from ``lib/simulator/maps/impl/*.ex`` so that a run projected onto the
ground plane is directly comparable with the original simulator. What is new
here is the vertical dimension:

* ``ceiling`` — how high drones may fly on this map.
* ``height`` per structure — the roof of each building. Outdoor maps use finite
  roofs, so a drone can climb over an obstacle instead of going around it.
  ``indoor_rooms`` keeps infinite walls: indoors there is nothing to fly over.

Structure heights are the only free parameters introduced by the 3D port; they
are declared as module constants so thesis experiments can vary them.
"""

from __future__ import annotations

from swarm_env.maps.base import INFINITE_HEIGHT, MapParams, Structure

# --- Altitude parameters of the 3D port ------------------------------------

OUTDOOR_CEILING = 300.0
INDOOR_CEILING = 60.0

CITY_BLOCK_HEIGHT = 90.0
SQUARE_OBSTACLE_HEIGHT = 120.0
MAZE_WALL_HEIGHT = 200.0

# Scattered islands vary in height on purpose: some are climbable at low cost,
# others are nearly as tall as the ceiling.
ISLAND_HEIGHTS = {
    1: 40.0,
    2: 60.0,
    3: 150.0,
    4: 80.0,
    5: 220.0,
    6: 50.0,
    7: 180.0,
    8: 70.0,
    9: 110.0,
    10: 260.0,
    11: 140.0,
    12: 45.0,
}


def _rect(id_: int, cx: float, cy: float, w: float, h: float, height: float) -> Structure:
    """Axis-aligned rectangle centred on ``(cx, cy)``, listed clockwise."""
    hw, hh = w / 2.0, h / 2.0
    return Structure(
        id=id_,
        points=(
            (cx - hw, cy - hh),
            (cx + hw, cy - hh),
            (cx + hw, cy + hh),
            (cx - hw, cy + hh),
        ),
        height=height,
    )


def _box(id_: int, x1: float, y1: float, x2: float, y2: float, height: float) -> Structure:
    """Axis-aligned rectangle from corner ``(x1, y1)`` to ``(x2, y2)``."""
    return Structure(
        id=id_,
        points=((x1, y1), (x2, y1), (x2, y2), (x1, y2)),
        height=height,
    )


# --- Maps ------------------------------------------------------------------


def clean_map() -> MapParams:
    """500x500 open map with no structures (``Simulator.Maps.CleanMap``)."""
    return MapParams(
        name="clean",
        width=500,
        height=500,
        ceiling=OUTDOOR_CEILING,
        spawn_point=(250.0, 250.0, 50.0),
        structures=(),
    )


def big_clean_map() -> MapParams:
    """1000x500 open map (``Simulator.Maps.BigCleanMap``)."""
    return MapParams(
        name="big_clean",
        width=1000,
        height=500,
        ceiling=OUTDOOR_CEILING,
        spawn_point=(500.0, 250.0, 50.0),
        structures=(),
    )


def city_map() -> MapParams:
    """500x500 city with eight 60x60 blocks (``Simulator.Maps.CityMap``)."""
    centers = [
        (125, 125),
        (250, 125),
        (375, 125),
        (125, 250),
        (375, 250),
        (125, 375),
        (250, 375),
        (375, 375),
    ]
    structures = tuple(
        _rect(i, cx, cy, 60, 60, CITY_BLOCK_HEIGHT)
        for i, (cx, cy) in enumerate(centers, start=1)
    )
    return MapParams(
        name="city",
        width=500,
        height=500,
        ceiling=OUTDOOR_CEILING,
        spawn_point=(250.0, 250.0, 50.0),
        structures=structures,
    )


def square_obstacle_map() -> MapParams:
    """1000x500 map with one 200x200 central block."""
    return MapParams(
        name="square_obstacle",
        width=1000,
        height=500,
        ceiling=OUTDOOR_CEILING,
        spawn_point=(200.0, 250.0, 50.0),
        structures=(
            Structure(
                id=1,
                points=((400, 150), (600, 150), (600, 350), (400, 350)),
                height=SQUARE_OBSTACLE_HEIGHT,
            ),
        ),
    )


def maze_corridors_map() -> MapParams:
    """1200x600 maze of staggered 120x80 blocks forming corridors."""
    rows = [
        (100, [150, 400, 650, 900, 1100]),
        (250, [275, 525, 775, 1025]),
        (400, [150, 400, 650, 900, 1100]),
        (530, [275, 525, 775, 1025]),
    ]
    centers = [(cx, cy) for cy, xs in rows for cx in xs]
    structures = tuple(
        _rect(i, cx, cy, 120, 80, MAZE_WALL_HEIGHT)
        for i, (cx, cy) in enumerate(centers, start=1)
    )
    return MapParams(
        name="maze_corridors",
        width=1200,
        height=600,
        ceiling=OUTDOOR_CEILING,
        spawn_point=(60.0, 300.0, 50.0),
        structures=structures,
    )


def indoor_rooms_map() -> MapParams:
    """1200x600 floor plan: ten rooms off a central hallway.

    Walls are ``INFINITE_HEIGHT`` — indoors the ceiling is the roof, so altitude
    only changes what the downward sensor sees, never where the drone can go.
    """
    room_w = 200
    door_w = 40
    top_y1, top_y2 = 20, 210
    bot_y1, bot_y2 = 390, 580
    x_starts = [40, 260, 480, 700, 920]

    structures: list[Structure] = []

    for room_num, x in enumerate(x_starts, start=1):
        structures.extend(
            _room_walls(x, room_num, room_w, door_w, top_y1, top_y2, "bottom")
        )
    for room_num, x in enumerate(x_starts, start=1):
        structures.extend(
            _room_walls(x, room_num + 5, room_w, door_w, bot_y1, bot_y2, "top")
        )

    # Hallway end caps.
    structures.append(_box(100, 0, 210, 40, 390, INFINITE_HEIGHT))
    structures.append(_box(101, 1120, 210, 1200, 390, INFINITE_HEIGHT))

    return MapParams(
        name="indoor_rooms",
        width=1200,
        height=600,
        ceiling=INDOOR_CEILING,
        spawn_point=(60.0, 300.0, 20.0),
        structures=tuple(structures),
    )


def _room_walls(
    x: float,
    room_num: int,
    w: float,
    door_w: float,
    y1: float,
    y2: float,
    door_side: str,
) -> list[Structure]:
    """Four 10-unit-thick walls, one of them split by a doorway."""
    x2 = x + w
    door_cx = x + w / 2.0
    door_left = door_cx - door_w / 2.0
    door_right = door_cx + door_w / 2.0
    base_id = room_num * 10
    h = INFINITE_HEIGHT

    left = _box(base_id + 1, x, y1, x + 10, y2, h)
    right = _box(base_id + 2, x2 - 10, y1, x2, y2, h)

    if door_side == "bottom":
        solid = _box(base_id, x, y1, x2, y1 + 10, h)
        door_a = _box(base_id + 3, x, y2 - 10, door_left, y2, h)
        door_b = _box(base_id + 4, door_right, y2 - 10, x2, y2, h)
    else:
        solid = _box(base_id, x, y2 - 10, x2, y2, h)
        door_a = _box(base_id + 3, x, y1, door_left, y1 + 10, h)
        door_b = _box(base_id + 4, door_right, y1, x2, y1 + 10, h)

    return [solid, left, right, door_a, door_b]


def scattered_islands_map() -> MapParams:
    """1200x600 open field with twelve irregular obstacles of varying height."""
    polygons = {
        1: ((120, 60), (200, 40), (220, 100), (160, 120)),
        2: ((280, 100), (350, 80), (370, 150), (310, 160), (270, 140)),
        3: ((180, 250), (320, 250), (320, 380), (180, 380)),
        4: ((500, 50), (580, 130), (420, 130)),
        5: ((520, 240), (640, 220), (680, 280), (660, 360), (560, 380), (500, 320)),
        6: ((780, 150), (840, 150), (840, 210), (780, 210)),
        7: ((850, 280), (960, 260), (1000, 320), (980, 400), (870, 390)),
        8: ((100, 450), (180, 430), (200, 500), (140, 530), (80, 500)),
        9: ((400, 460), (500, 440), (520, 520), (420, 540)),
        10: ((1050, 60), (1150, 60), (1150, 160), (1050, 160)),
        11: ((1060, 400), (1160, 380), (1180, 460), (1100, 500), (1040, 460)),
        12: ((750, 480), (810, 470), (820, 530), (760, 540)),
    }
    structures = tuple(
        Structure(id=i, points=pts, height=ISLAND_HEIGHTS[i])
        for i, pts in polygons.items()
    )
    return MapParams(
        name="scattered_islands",
        width=1200,
        height=600,
        ceiling=OUTDOOR_CEILING,
        spawn_point=(60.0, 300.0, 50.0),
        structures=structures,
    )
