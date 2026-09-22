# Design notes

How the Elixir Swarm Simulator's semantics were carried into a 3D Gymnasium
environment, what was added, what was deliberately changed, and why. Written to
be quotable in the thesis methodology chapter.

Reference repo: `https://github.com/FLAGlab/Elixir-Swarm-Simulator`
(local fork at `../Tesis`).

---

## 1. Parity with the Elixir simulator

| Concept | Elixir source | Python port |
|---|---|---|
| Point agent | `lib/simulator/point_agent.ex` | `SwarmWorld.positions[i]` in `world.py` |
| Map parameters | `lib/simulator/maps/map_params.ex` | `MapParams` in `maps/base.py` |
| Map registry | `lib/simulator/maps/maps.ex` | `maps/__init__.py` |
| The seven maps | `lib/simulator/maps/impl/*.ex` | `maps/impl.py` |
| Geometry helpers | `lib/simulator/algorithms/helpers/geometry.ex` | `geometry.py` |
| Proximity detection | `lib/simulator/environment/proximity_detector.ex` | `SwarmWorld._compute_neighbors` |
| Communication relay | `lib/simulator/environment/communication_relay.ex` | `SwarmWorld._share_beliefs` |
| Knowledge store | `lib/simulator/algorithms/helpers/knowledge_store.ex` | per-drone `belief` array |
| Movement algorithms | `lib/simulator/algorithms/impl/*.ex` | `baselines/policies.py` |

Constants taken from the simulator rather than invented:

| Constant | Value | Elixir origin |
|---|---|---|
| step size | `5` | `@step_size` in `random_walk.ex` / `heatmap_walk.ex` |
| detection radius | `50` | `:detection_radius` in `config/config.exs` |
| coverage cell size | `20` | `@cell_size` in `heatmap_walk.ex` |
| arrival threshold | `3` | `@arrival_threshold` in `aim_random_walk.ex` |
| grid dimensions | `div(w, cell) + 1` | `Geometry.build_cell_grid/3` |

The 2D primitives keep the *exact* edge conventions of the Elixir code, not
merely equivalent ones:

* `point_in_polygon` uses a right-cast ray with a half-open `y` test
  (`y1 <= py < y2`), so points on horizontal edges resolve identically;
* `segments_intersect` uses strict sign products (`d1 * d2 < 0`), so segments
  that merely touch — as they do at every wall corner of `indoor_rooms` — are
  not reported as collisions.

`tests/test_maps.py::ELIXIR_FOOTPRINTS` pins every map's width, height, spawn
point and structure count, so a drift from the simulator fails the suite rather
than passing silently.

## 2. The third coordinate

### Obstacles become prisms

Each `Structure` is its 2D polygon extruded from the ground (`z = 0`) to a
`height`. `MapParams` gains a `ceiling`, the maximum altitude.

Collision (`geometry.path_collides`) generalises the Elixir rule per structure:

1. clip the move `p → q` to the part flown **below** that structure's roof;
2. if nothing remains (the whole move is over the roof), the structure cannot
   be hit;
3. otherwise apply the original 2D test to the clipped sub-segment — blocked if
   an endpoint is inside the footprint or the sub-segment crosses a wall.

With `height = ∞` for every structure this reduces exactly to
`Geometry.path_collides?/3`, which is the property
`test_infinite_wall_reproduces_the_2d_rule` checks.

Roof heights are the only free parameters of the maps themselves. By default
every finite roof is **redrawn uniformly in `building_height_range` (30–180) on
each reset**, from the world's seeded RNG, so episodes are reproducible but a
policy cannot memorise one skyline. The range straddles the top of the scanning
band (120) on purpose: some roofs can be overflown while scanning, others force
a choice between going around and climbing out of the band. Infinite walls
(`indoor_rooms`) stay infinite.

With `random_building_heights=False` the nominal heights in `maps/impl.py`
apply:

| Map | Nominal roofs | Rationale |
|---|---|---|
| `city` | 90 | low blocks, cheap to overfly |
| `square_obstacle` | 120 | one obstacle at the edge of the scanning band |
| `maze_corridors` | 200 | tall enough that going around usually wins |
| `scattered_islands` | 40–260 | varied, so altitude choice differs per obstacle |
| `indoor_rooms` | ∞ | indoors there is nothing to fly over |

Random roofs weaken the character of `maze_corridors`: with most blocks below
180, many corridors can be cut across from above. Narrowing
`building_height_range` per experiment restores it.

### Drones are spheres

Elixir agents are points and may overlap. Here every drone is a sphere of
radius `drone_radius` (5), and two drones may never come closer than two radii.
The check covers the **whole motion of the tick**, not only its end point
(`geometry.swept_min_distances`: closest approach of two straight-line moves),
so two fast drones cannot pass through each other between ticks.

Resolution is simultaneous and order-independent: every moving drone whose path
conflicts with another drone's path is stopped, and the check repeats until no
conflict is left. Stopping a drone cannot create a new overlap because every
position at the start of a tick is already clear, so the loop always ends — at
worst with the whole swarm in place. A stopped drone gets the
`drone_collision` penalty; a drone that was not moving is never blamed.

**Walls: sliding instead of stopping.** Elixir rejects a colliding move
outright. With a learned policy that rule produced drones frozen against
buildings: a rejected move leaves the drone where it was, so its next
observation is the same and a deterministic policy repeats the same blocked
move. Measured on the first territorial model (`city`, 4 drones, 800 ticks), two
of four drones spent 520–700 ticks pushing against one wall, and every tick they
were "still" was a blocked tick. Now a blocked move keeps its longest
collision-free part — sliding along the wall, or only climbing — and the
observation carries two `contact` flags (stopped by a building / by a drone), so
being stuck is visible to the policy. The collision penalty applies either way,
so avoiding walls is still learned. `wall_sliding=False` restores the Elixir
rule.

Walls still collide with the drone's **centre**, exactly as in Elixir; inflating
every polygon by the radius is a possible refinement, not done yet.

Spheres make the Elixir spawn — every agent on one point — impossible, so the
swarm spawns on the nearest open slots of a square lattice around the spawn
point (spacing three radii, first slot on the spawn point itself). A useful side
effect: drones no longer start with identical observations, which previously let
a deterministic shared policy keep two drones stacked forever.

### Sensing makes altitude matter

A drone carries a downward camera with fixed field of view, so the observed
ground disc has radius `r(z) = z · tan(fov/2)`, capped by `max_sensor_radius`.
The image only resolves usable detail inside a band
`[min_scan_altitude, max_scan_altitude]`; outside it, `r = 0` and the drone
sweeps nothing.

This creates the trade-off that justifies the third coordinate:

* climbing widens the sweep, up to `best_altitude`;
* climbing over a building to avoid it pushes the drone out of the band, so
  obstacle avoidance costs coverage;
* a cell under a roof higher than the drone is not observed — the camera cannot
  see through a roof.

Without such a term, altitude would be free and the task would collapse back to
2D. Defaults: `fov = 90°` (so `r = z`), band `[10, 120]`, hence
`best_altitude = 120` and `best_radius = 120`.

## 3. RL formulation

### Shared policy, one drone per sub-environment

`SwarmPatrolVecEnv` presents each drone as an SB3 sub-environment of a single
shared world: one tick advances all drones, each gets its own local observation
and its own reward. One network is trained on `n_drones` streams (parameter
sharing, independent rewards).

Reasons:

* it preserves the simulator's rule that an agent acts on local information;
* swarm size is a scenario parameter, not a network dimension, so a policy
  trained with 4 drones flies with 10;
* the exported ONNX graph is `observation → action` for **one** drone, which is
  what Ortex needs to drop a learned algorithm into the Elixir simulator beside
  the classical ones.

The alternatives were rejected: a centralized joint policy fixes the swarm size
into the action space and does not transfer to Elixir; a single learner beside a
classical swarm learns to exploit its companions rather than to cooperate. The
latter is still available as `SwarmPatrolEnv` for comparison studies.

### Action space

`Box(-1, 1, (3,))`, a velocity command scaled by
`(max_step, max_step, max_vertical_step)`. Continuous because PPO handles it
natively and the graph stays small; three-dimensional because the point-agent
model of the simulator has no attitude to speak of.

### Reward

The task is a **territorial patrol**: explore the map, then split it into
sub-zones and have each drone keep to its own. Per drone, per tick:

```
exploration = Σ_{cells nobody had seen, seen now} 1 / n_discoverers(cell)   / frontier_cells
territory   = |cells seen now that the drone owned|                        / cells_per_scan
patrol      = Σ_{own cells seen now} max(idleness − 1, 0)                   / cells_per_scan
intrusion   = |cells seen now that another drone owned|                    / cells_per_scan

reward =   w_exploration · exploration          (1.0)
         + w_territory   · territory            (0.5)
         + w_territory_patrol · patrol          (1.0)
         − w_intrusion   · intrusion            (0.5)
         − w_drone_collision · stopped_by_drone (1.0)
         − w_collision       · stopped_by_wall  (0.5)
         + w_coverage · previous_patrol_gain    (0.0)
         − w_step − w_altitude_energy · z/ceiling − w_global_idleness · mean_idleness
```

**Ownership.** Each drone has a familiarity with every cell: `+1` whenever it
sees the cell, times `familiarity_decay` (0.995, half-life ~140 ticks) every
tick. A cell belongs to the drone with the highest familiarity, if that reaches
`claim_threshold` (0.5). A drone therefore owns what it has been watching
lately, and loses what it stops watching. Scores use ownership *before* the
tick's sightings, so newly discovered cells pay exploration, not territory.

Design points:

* **Two phases from one reward.** At the start almost everything is unexplored
  and exploration dominates. Once the map is known that term is zero, and what
  is left pays for watching one's own ground and penalises watching anyone
  else's — so drones stop roaming and settle, each in a zone of its own. No
  phase switch is programmed; the transition happens when the map runs out.
* **"Visit what is visited" needs exclusivity.** Rewarding revisits alone would
  pile the whole swarm onto the most visited spot. The intrusion penalty is what
  makes it "revisit *your* ground", and it is the term that produces the
  partition.
* **Normalisation.** `frontier_cells` is the number of unseen cells a drone
  uncovers per tick at full speed (the leading edge of its footprint), and
  `cells_per_scan` the cells in a full footprint, so each sensing term reads 1
  for a tick done as well as possible. The terms have to stay commensurable: an
  earlier version of the previous reward put its main term at ~0.005 per tick
  against a collision penalty of 0.5, and PPO solved it by climbing above every
  rooftop — where nothing can block a move — and never patrolling again.
* **No shortcut in doing nothing.** Hiding above the scanning band earns exactly
  zero, and hovering together at the spawn point is negative because the drones
  watch each other's ground.
* **Settled, not frozen.** The first version had no reason to move once
  settled: in test runs two drones covered their zones well while two others
  froze and left ground unwatched. `territory_patrol` fixes that. It pays for
  each own cell refreshed by how long it went unwatched, minus the one tick of
  ageing every cell gets before the camera looks; without that `− 1` a hovering
  drone was paid ~1 per tick for "refreshing" what it never left, which the
  first scripted check caught. A drone now earns nothing by hovering and more
  the larger the zone it keeps fresh, while intrusion keeps zones apart.

  Scripted check, `city`, 4 drones, from the same explored map with one drone
  per quadrant, next 400 ticks, 5 seeds:

  | strategy | swarm reward |
  |---|---|
  | sweep a radius-70 area around one's post | **806 – 1158** |
  | freeze in place | 530 – 712 |
  | roam the whole map (`aim_random_walk`) | −28 – 283 |

  `tests/test_world.py::test_once_the_map_is_known_sweeping_your_zone_pays_most`
  pins this order. Without the spread-out start the comparison is noisy: where a
  scripted explorer stops is arbitrary, and two drones stopping on top of each
  other rightly makes any stay-put strategy pay for the overlap.
* The previous whole-map reward (`coverage`: refreshing stale ground anywhere,
  split between drones that see it together) is still available at weight 0,
  for comparison.

### Observation

One flat, normalised `float32` vector (288 values by default), all of it local:

| block | size | why |
|---|---|---|
| `position` | 3 | the drone knows where it is (GPS); also encodes map bounds |
| `velocity` | 3 | last realised displacement |
| `contact` | 2 | last move stopped by a building / by another drone |
| `camera` | 3 | sweep width, in-band flag, signed distance to `best_altitude` |
| `unexplored_patch` | 49 | where the exploration reward is still to be earned |
| `own_territory_patch` | 49 | the ground the territory reward pays for |
| `others_territory_patch` | 49 | the ground the intrusion penalty charges for |
| `idleness_patch` | 49 | how stale nearby ground is believed to be |
| `skyline_patch` | 49 | local obstacle heights, relative to own altitude |
| `neighbors` | 32 | four nearest drones from the radio table, 8 values each |

Each patch mirrors one reward term, so every term the policy is paid for is
visible in what it observes. Neighbour entries carry the direction to the
drone's last known position, its distance on three scales (map diagonal, radio
range, and body contact — 1 when the spheres touch, 0 beyond three body widths,
which is the scale collisions are decided at), the age of the news, and a
presence flag.

Patches are egocentric and pooled by `patch_stride`, so a 7×7 window covers
14×14 cells (280×280 map units) without inflating the vector. Cells outside the
map read as "nothing to explore, nobody's, and a wall", so the boundary is
learnable from the observation alone.

A flat `Box` is used rather than a `Dict` so the policy is a plain MLP that
exports to ONNX as a single graph.

### Beliefs and communication

The world holds the ground truth (idleness, who saw what, every drone's
familiarity), used for the reward and the metrics. Observations only read what
each drone knows:

* its own sightings, aged every tick — idleness and explored ground;
* a **radio table** with one row per drone: last known position, a copy of that
  drone's familiarity map, and the age of the news.

Every tick each drone refreshes its own row and every other row ages by one;
copies of other drones' familiarity decay exactly like the real thing. Drones
within `comm_radius` then swap tables and keep, for each row, whichever report
is fresher — position and territory travel together as one status message —
and merge idleness (fresher value wins) and explored ground (union). This is the
`CommunicationRelay` + `KnowledgeStore` pair of the Elixir simulator, extended
from "neighbours only" to multi-hop gossip. Merging reads a snapshot, so news
moves one hop per tick: a drone two hops away is heard of one tick late, and the
age field says so.

The default `comm_radius` is 150, where Elixir uses 50: with 50, news barely
crosses a map before going stale. `comm_radius=50` restores the Elixir value.
`communication=False` turns every exchange off, and `local_belief=False` swaps
all beliefs for the ground truth — two ablations that measure what the radio
and the locality constraint are worth.

## 4. Deliberate divergences

| Divergence | Why |
|---|---|
| Synchronous tick instead of independent 30 ms timers | reproducibility; RL needs a deterministic `(state, action) → state` map. The Elixir version's message ordering is already made deterministic per agent by its `pending_received` buffer, so this is the same intent taken further. |
| Territorial patrol task instead of `ObjectiveServer` | the objective-search task has no dense signal; a patrol that explores and then partitions the map was the chosen thesis task. The objective can be added later as a second task mode. |
| Drones are spheres that collide, and spawn in a formation | requested for the thesis; overlapping point agents are unrealistic for drones. `drone_radius=0, spawn_spacing=0` restores the Elixir agents. |
| Multi-hop gossip with `comm_radius=150` | drones must know where the rest of the swarm is to partition the map; Elixir's relay only reaches direct neighbours within 50. |
| Random roof heights per episode | so a policy learns to read the skyline instead of memorising one. |
| Target-seeking baselines repick their target when another drone blocks them | Elixir agents never block each other; without this, two drones heading for each other deadlock for the rest of the episode. |
| Baselines hold `best_altitude` | a 2D algorithm lifted into 3D has no altitude policy; holding the best scanning height is the strongest fair reading, and makes the comparison about *where* they fly, not *how high*. |
| Cells under buildings are not patrollable | there is no ground to observe there; including them would cap coverage below 100% for reasons unrelated to policy quality. |
| Positions are floats, not integers | the Elixir agents use integer pixels; continuous control needs real-valued positions. Collision and grid rules are unchanged by this. |

## 5. Open items

* PSO / ACO / GWO baselines are not ported yet (`ant_colony.ex`,
  `particle_swarm.ex`, `grey_wolf.ex`). They matter for the comparison chapter.
* The Ortex inference path on the Elixir side is not wired up; `export_onnx.py`
  produces the graph and a signature file, nothing consumes them yet.
* No `VecNormalize`. If observation normalisation is ever added, its running
  statistics must be exported alongside the ONNX graph or folded into it,
  otherwise Elixir-side inference silently diverges.
* Curriculum and transfer (train on `city`, evaluate on `scattered_islands`)
  are supported by the code but not yet scripted.
* Walls collide with a drone's centre, not its sphere.
* The territorial weights (0.5 / 0.5) and the familiarity half-life were chosen
  by reasoning and scripted checks, not tuned; they are the natural knobs for a
  sensitivity study.
