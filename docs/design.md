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

Roof heights are the only free parameters the port introduces. They are module
constants in `maps/impl.py`:

| Map | Roofs | Rationale |
|---|---|---|
| `city` | 90 | low blocks, cheap to overfly |
| `square_obstacle` | 120 | one obstacle at the edge of the scanning band |
| `maze_corridors` | 200 | tall enough that going around usually wins |
| `scattered_islands` | 40–260 | varied, so altitude choice differs per obstacle |
| `indoor_rooms` | ∞ | indoors there is nothing to fly over |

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

Per drone, per tick:

```
gain      = Σ_{cells seen} idleness_before(cell) / n_refreshers(cell)
reward    = w_coverage · gain / cells_per_scan
          − w_collision · blocked
          − w_step
          − w_altitude_energy · z / ceiling
          − w_global_idleness · mean_normalised_idleness
```

Design points:

* **Idleness-weighted, not novelty-weighted.** Paying by idleness rather than by
  "first visit" makes the task a patrol (keep coming back) rather than a sweep
  (cover once and stop). It is the standard criterion in the multi-agent patrol
  literature.
* **Credit is split between drones that see the same cell in the same tick.**
  Stacking the swarm on one spot then pays no more than a single drone would,
  which prices out clustering without any explicit separation term.
* **Normalised by `cells_per_scan`** — the gain reads as "staleness cleared, in
  ticks, per unit of full sweep", independent of map size, cell size and sensor
  settings. In steady state consecutive sweeps overlap heavily, so only the
  leading crescent is stale and the term lands near **1 per tick** for a
  competent patrol (measured: 1.10 for `heatmap_walk`, 1.21 for
  `aim_random_walk`, 0.42 for `random_walk` on `city`).

  This scale is load-bearing, and getting it wrong is instructive: an earlier
  version also divided by `max_idleness`, putting coverage at ~0.005 per tick
  against a collision penalty of 0.5. PPO duly found the optimum of that reward
  — climb above every rooftop, where no collision is possible, and stop
  patrolling altogether (mean altitude pinned at the ceiling, idleness
  saturated). Reward terms have to be commensurable, not merely correctly
  signed.
* Only `coverage` and `collision` are on by default. `step`,
  `altitude_energy` and `global_idleness` exist for ablations —
  `global_idleness` in particular turns the reward from individual into
  partly shared, which is a natural experiment to report.

### Observation

One flat, normalised `float32` vector (123 values by default), all of it local:

| block | size | why |
|---|---|---|
| `position` | 3 | the drone knows where it is (GPS); also encodes map bounds |
| `velocity` | 3 | last realised displacement — reveals a blocked move |
| `camera` | 3 | sweep width, in-band flag, signed distance to `best_altitude` |
| `idleness_patch` | 49 | what the drone *believes* is stale nearby |
| `skyline_patch` | 49 | local obstacle heights, relative to own altitude |
| `neighbors` | 16 | four nearest neighbours, relative positions + presence |

Patches are egocentric and mean/max-pooled by `patch_stride`, so a 7×7 window
covers 14×14 cells (280×280 map units) without inflating the vector. Cells
outside the map read `0` idleness and `1` height, i.e. "nothing to patrol, and a
wall" — the boundary is learnable from the observation alone.

A flat `Box` is used rather than a `Dict` so the policy is a plain MLP that
exports to ONNX as a single graph.

### Beliefs and communication

The world holds the true idleness field (used for reward and metrics) and, per
drone, a `belief` field used **only** for observations. Beliefs age every tick,
reset where the drone looks, and merge with neighbours' beliefs by taking the
fresher (lower) value — the analogue of `KnowledgeStore.merge/2`. Merging works
from a snapshot, so information travels one hop per tick and a drone cannot
relay what it just received.

`local_belief=False` swaps the belief for the global truth: an ablation that
measures how much the locality constraint costs.

## 4. Deliberate divergences

| Divergence | Why |
|---|---|
| Synchronous tick instead of independent 30 ms timers | reproducibility; RL needs a deterministic `(state, action) → state` map. The Elixir version's message ordering is already made deterministic per agent by its `pending_received` buffer, so this is the same intent taken further. |
| Reward-bearing patrol task instead of `ObjectiveServer` | the objective-search task has no dense signal; patrol was the chosen thesis task. The objective can be added later as a second task mode. |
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
