# Design notes

Why the environment is built the way it is: what was copied from the Elixir
simulator, what was changed, and the evidence behind each change. For a
walkthrough of how everything works, read the [README](../README.md) first.

Elixir reference: <https://github.com/FLAGlab/Elixir-Swarm-Simulator> (local
fork in `../Tesis`).

## 1. What is copied from Elixir

| Elixir | Python |
|---|---|
| `maps/map_params.ex`, `maps/maps.ex` | `maps/base.py`, `maps/__init__.py` |
| `maps/impl/*.ex` (7 maps) | `maps/impl.py` |
| `algorithms/helpers/geometry.ex` | `geometry.py` |
| `environment/proximity_detector.ex` | `SwarmWorld._compute_neighbors` |
| `environment/communication_relay.ex` + `helpers/knowledge_store.ex` | `SwarmWorld._communicate` |
| `algorithms/impl/{static,random_walk,aim_random_walk,heatmap_walk}.ex` | `baselines/policies.py` |

Constants taken from the simulator:

| Constant | Value | Where it comes from |
|---|---|---|
| step per tick | 5 | `@step_size` in `random_walk.ex`, `heatmap_walk.ex` |
| grid cell | 20 | `@cell_size` in `heatmap_walk.ex` |
| grid size | `div(w, cell) + 1` | `Geometry.build_cell_grid/3` |
| arrival threshold | 3 | `@arrival_threshold` in `aim_random_walk.ex` |
| radio range | 50 in Elixir, 150 here | `:detection_radius` in `config/config.exs` (see section 4) |

The 2D geometry keeps the Elixir edge cases, not just the same idea:
`point_in_polygon` uses `y1 <= py < y2`, and `segments_intersect` ignores
segments that only touch (this matters at every wall corner of `indoor_rooms`).
`tests/test_maps.py` checks every map's size, spawn point and number of
structures against the Elixir files.

## 2. Altitude

**Buildings.** Each structure is its polygon extruded up to a height. A move is
tested only against the part of it that is below each roof
(`geometry.path_collides`). With every height set to infinity this is the
Elixir rule, which `test_infinite_wall_reproduces_the_2d_rule` checks.

**Random roofs.** Each reset draws every finite roof from 30 to 180. The range
straddles the top of the camera band (120), so some buildings can be crossed
while scanning and others can't. Heights come from the world's seeded RNG, so a
seed still reproduces an episode. The nominal heights in `maps/impl.py` (city
90, square 120, maze 200, islands 40 to 260) apply with
`random_building_heights=False`. One side effect: with random roofs many maze
blocks become low enough to fly over, so the maze stops acting like a maze.

**Camera.** The ground disc a drone sees has radius `z * tan(fov / 2)`, but only
between altitude 10 and 120. Without that band, flying at the ceiling would
always be best and altitude would stop mattering. With the defaults (90 degree
field of view) the best altitude is 120 and the disc radius there is 120.

## 3. Learning setup

**One shared policy, one sub-environment per drone** (`vec_env.py`). All
drones live in the same world; PPO sees them as parallel environments and
trains one network on all of them. Each drone decides from its own observation,
as Elixir algorithms do; the number of drones is not part of the network; and
the exported model is exactly one drone's decision function, which is what an
Elixir algorithm module needs.

**Action:** velocity in x, y, z, each in [-1, 1], scaled by the step size.

**Observation:** 288 numbers, all local. The five 7x7 windows (unexplored, own
cells, other drones' cells, idleness, building heights) each match a reward
term, so the policy can see what it is paid for. Details in the README.

**Reward.** Per drone and tick:

```
exploration  = sum over newly discovered cells of 1 / (drones that discovered it)   / frontier_cells
territory    = own cells seen                                                       / cells_per_scan
patrol       = sum over own cells seen of max(idleness - 1, 0)                      / cells_per_scan
intrusion    = other drones' cells seen                                             / cells_per_scan

reward = 1.0 exploration + 0.5 territory + 1.0 patrol - 0.5 intrusion
         - 1.0 (stopped by a drone) - 0.5 (hit a building)
```

A cell belongs to the drone that has watched it most lately: familiarity goes
+1 per sighting and decays by 0.995 per tick (half-life about 140 ticks); the
highest familiarity above 0.5 wins. `frontier_cells` (new cells uncovered per
tick at full speed) and `cells_per_scan` (cells in a full camera disc) scale
each term so that 1 means a perfect tick.

Things learned while building it:

* **Scale matters.** A first version of the old reward was about 0.005 per tick
  against a 0.5 collision penalty. PPO learned to climb above every roof, where
  nothing can be hit, and stopped patrolling. The terms now have comparable
  size.
* **Revisits need an owner.** Paying for any revisit would pile everyone on the
  same spot. The intrusion penalty is what splits the map.
* **Settled drones froze.** With only `territory`, hovering was as good as
  moving. `patrol` pays for own cells by how stale they were. The `- 1` matters:
  the grid ages every cell before the cameras look, so without it a hovering
  drone would earn about 1 per tick.
* **Drones got stuck on walls.** When a blocked move was cancelled, the drone's
  next observation was the same, and a deterministic policy repeated the move.
  In the first trained model, 2 of 4 drones spent 520 to 700 of 800 ticks
  pushing one wall. Now a blocked move keeps its longest free part (slide along
  the wall, or only climb) and the observation has two "I was blocked" flags.

Scripted check of the reward (`city`, 4 drones, map already explored, one drone
per quadrant, next 400 ticks, 5 seeds), pinned by
`test_once_the_map_is_known_sweeping_your_zone_pays_most`:

| Strategy | Swarm reward |
|---|---|
| sweep a radius-70 area around its post | 806 to 1158 |
| hover in place | 530 to 712 |
| roam the whole map (`aim_random_walk`) | -28 to 283 |

**Radio.** Each drone keeps one row per drone: last known position, a copy of
its familiarity, and the age of that news. Every tick rows age by one, each
drone refreshes its own row, and drones in range swap tables keeping the newer
row. Idleness beliefs merge by minimum and explored cells by union. Merging
reads a copy taken before the round, so news moves one hop per tick.

## 4. Differences from Elixir

Every one of these can be switched back in `SwarmConfig`.

| Change | Reason | Back to Elixir |
|---|---|---|
| One synchronous tick instead of one 30 ms timer per process | RL needs the same result for the same state and action | not possible, by design |
| Drones are spheres (radius 5) and can't touch | realism; requested for the thesis | `drone_radius=0` |
| Spawn in a formation instead of one point | spheres can't share a point; also stops two drones starting with identical observations | `spawn_spacing=0` (with radius 0) |
| Slide along walls instead of cancelling the move | stuck drones (section 3) | `wall_sliding=False` |
| Multi-hop radio with range 150 | to split the map drones need to know where the others are; with 50 news rarely crosses the map | `comm_radius=50` |
| Random roof heights | the policy has to read the buildings, not memorise them | `random_building_heights=False` |
| Patrol task instead of `ObjectiveServer` | chosen thesis task; the search task gives almost no reward signal to learn from | no objective mode yet |
| Baselines pick a new target when a drone blocks them | Elixir agents never block each other, so the ports would deadlock | not needed with radius 0 |
| Baselines fly at the best camera altitude | a 2D algorithm has no altitude rule; this is the fairest one | n/a |
| Cells under buildings don't count | there is no ground there to watch | n/a |
| Float positions | continuous actions; grid and collision rules don't change | n/a |

## 5. Results so far

`city`, 4 drones, 800 ticks, 3 episodes, same seeds (`scripts/evaluate.py`):

| Policy | Explored | Late intrusion | Late speed | Mean idleness | Drone collisions | Swarm reward |
|---|---|---|---|---|---|---|
| hover | 18% | 71% | 0.0 | 143 | 0% | -536 |
| random_walk | 54% | 48% | 3.8 | 108 | 1.2% | 177 |
| aim_random_walk | 100% | 51% | 4.9 | 43 | 0.5% | 523 |
| heatmap_walk | 100% | 58% | 4.4 | 53 | 0.8% | 603 |
| PPO (`runs/patrol_city`, 600k steps) | 100% | 5% | 7.6 | 10 | 0% | 3482 |

The same network before training explores 6% of the map, and random actions
30%, so the behaviour comes from training and not from the environment. The
training curve flattens after about 300k steps.

Open problem: the trained drones fly almost at full speed all the time (top
speed is about 8.7). Nothing in the reward charges for speed, and faster
sweeping refreshes more cells. A speed or energy cost is the next change to try.

## 6. Pending

* Port PSO, ACO and GWO (`particle_swarm.ex`, `ant_colony.ex`, `grey_wolf.ex`).
* Run the exported ONNX model inside Elixir through Ortex. The export works and
  matches SB3 to about 1e-7; nothing on the Elixir side uses it yet.
* Anomalies (the second half of the thesis question) are not modelled yet.
* Walls collide with the drone's centre, not its sphere.
* If observation normalisation (`VecNormalize`) is ever added, its statistics
  must be exported too, or Elixir will feed the model different numbers.
* The reward weights and the familiarity half-life have not had a sensitivity
  study.
