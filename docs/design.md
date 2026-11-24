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
| radio range | 50 in Elixir, 150 here | `:detection_radius` in `config/config.exs` (see section 5) |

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

**Observation:** 307 numbers, all local (288 without anomalies). The five 7x7
windows (unexplored, own cells, other drones' cells, idleness, building
heights) each match a reward term, so the policy can see what it is paid for,
and so do the anomaly and base blocks (section 4). Details in the README.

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

## 4. Anomalies

The second half of the thesis question: respond to anomalies, not only cover
the map. Code in `anomalies.py`; nothing like it exists in the Elixir
simulator.

**Model.** Walkers move on open ground. Authorized ones carry an identifier
from a registry that every drone and the base know; intruders carry none, or
one the registry lacks. "Anomaly" means exactly "identifier not in the
registry", so the rule a drone applies is a lookup, not something learned.
What is learned is where to fly: find intruders, stay on them, and get the
news to the base.

Defaults: 3 authorized walkers present all episode, 3 intruders arriving at a
random tick in the first 75% of the episode and staying 150 to 350 ticks,
walking at 1.5 per tick (drones fly at 5). Intruders enter from the border.

**Sensing.** A walker is seen when it is inside a drone's camera disc (same
band and radius as the ground cells). The identifier is read at the same
moment, from any altitude in the band.

**Reports.** Each drone keeps one row per anomaly: last position seen and age.
Rows travel over the radio like the drone table (newest wins, one hop per
tick). The base sits at the spawn point (its z is a mast height of 50 in most
maps) with range `comm_radius`. Drones in range hand in their rows and receive
the base's acknowledgements, which then spread back over the radio. The
observation's `pending` flag is "I know an anomaly that is not acknowledged",
which is what a drone needs to decide whether to carry news home.

**Tracker and handoff** (`AnomalyTracker._assign`). Each anomaly has one
tracker: the first drone to see it, the nearest if several do. The tracker
keeps the job while it keeps the anomaly in view, and drops it after
`release_after` (60) ticks without seeing it. When another drone comes so
close that the anomaly is inside its camera disc too, the job passes to it
(the nearest such drone). Only a drone that started seeing the anomaly after
the tracker took the job counts (`view_since > last_handoff`), and only once it
has kept the anomaly in view for `handoff_confirm` (10) ticks; until then the
tracker keeps the job. The drone that handed it over cannot take it back for
`handback_after` (60) ticks, and a drone that takes a job keeps it at least
`handoff_cooldown` (10) ticks.

How "two drones very close" was chosen. Four rules came before this one:

| Rule | Problem |
|---|---|
| camera discs touch | neighbours' discs touch a lot (the tracker's touches another 31% of tracked time under the trained model, 77% under `heatmap_respond`); replaying 10 recorded episodes gave 51-83 handoffs per episode, most handed straight back |
| intruder in the other's zone + discs touch | works (3-5 handoffs per episode) but ties the rule to the territory map |
| discs touch + other drone nearer the intruder | no zones and no bouncing, but a drone flying right over its intruder is always the nearest and never hands it over: `heatmap_respond` dropped to 0.9 handoffs per episode |
| other drone also sees it + no immediate hand-back | fires for a tracker on top of its intruder, but drones flying together pass the intruder around: `hover` made 12.6 handoffs per episode with nobody moving |
| **a drone that comes into view after the tracker took it + no immediate hand-back** | chosen: `hover` 2.1, `heatmap_respond` 4.9 (3 intruders), the trained model 3.2 (5 intruders) |

The two drones can be up to 240 apart (two radii of 120) while both see the
anomaly, beyond the 150 radio range. The acknowledgement travels with the
handoff anyway: the handoff is treated as one direct message.

Why the confirmation. Measured on P3 (`runs/anomalies_near_handoff_ckpt`, 800k
checkpoint, 5 intruders, 10 episodes) with the rule above minus the
confirmation, the two drones were a median 206 apart at the handoff, close to
the edge of both cameras: the receiver was usually a drone patrolling past
that clipped the intruder with its camera and took a job it was not going to
do. It had the intruder in view only 60% of the next 60 ticks, and in half the
handoffs the intruder went unseen by everybody at least once in the next 10
ticks. Under `heatmap_respond`, whose receiver does follow, the same rule gave
96% and 100%, so the rule itself was fine and what was missing was a sign that
the receiver meant it. Ten ticks in view is that sign: a drone crossing the
edge of the intruder's surroundings at full speed is out again sooner.

**Reward.**

```
detection = first sighting of an anomaly, split between the drones that saw it   (once)
tracking  = number of anomalies the drone is the tracker of and has in view       (every tick)
keep      = 1 if the drone has at least one of its anomalies in view               (every tick)
release   = anomalies the drone dropped after losing them for release_after       (once)
report    = new anomaly handed to the base, split between the deliverers         (once)

reward += 10 detection + 1.0 tracking + 1.0 keep - 2.0 release + 5 report
```

`keep` and `release` encode the rule agreed with the advisor for several
intruders in one camera: keep as many in view as possible, and when that gets
too hard, keep following one instead of losing them all. `tracking` alone
already pays for every intruder in view; what it did not do was make losing
the last one worse than losing one of several, so a drone could let all of
them go and patrol, which pays too. With `keep` at its default the first
intruder in view is worth twice each of the others (with tracking at 2.5, as in
P2 and P3, 3.5 against 2.5). `release` charges for letting one go for good.
Measured on P3 before these terms existed: when a drone started having two or
more intruders in view, 30 ticks later it had lost all of them in 19% of the
cases, and the rest of the swarm had not picked them up either.

Only the tracker is paid for tracking, so a second drone joining gains nothing
and loses its patrol reward. With `handoff=False` the tracking point is split
between every drone watching instead (the first trained model used this). Tracking at 1.0 per tick is about what a settled drone earns
patrolling, so following an intruder is worth it but not by a landslide; the
policy has to weigh it.

**Observation.** Two slots for the nearest known anomalies (direction and
distance to the last known position, "that spot is in my camera now",
"this one is my job", staleness, used) and a base block (direction, distance,
in range, pending). "My job" is "I am its tracker", or, when nobody tracks it,
"no drone in my radio table is nearer to it"; with `handoff=False` it is only
the second.

**Scripted check.** `city`, 4 drones, 800 ticks, 10 episodes, handoff on:

| Policy | Tracked | Report delay | Handoffs | Swarm reward |
|---|---|---|---|---|
| heatmap_walk | 28% | 58 | 4.2 | 880 |
| heatmap_respond (the tracker follows) | 68% | 85 | 4.9 | 1249 |

The reward prefers answering, and `test_responding_pays_more_than_only_patrolling`
pins that. The longer report delay is the real cost of answering: the drone
following an intruder drifts away from the relay chain.

**Measuring how intruders are followed** (`tracking_quality.py`, third table
of `evaluate.py`). Groups: when a drone starts having 2+ intruders in view,
whether 30 ticks later it still has at least one (`keep 1+`) and what share of
them (`kept`). Handoffs: share of the next 60 ticks the receiver has the
intruder in view (`recv view`), share of handoffs after which somebody saw it
every one of the next 10 ticks (`no gap`), and share that went back to the
giver within 120 ticks (`bounced`). `releases` in the second table counts
intruders dropped after being lost for `release_after` ticks.

**`heatmap_group`** is the scripted reference for that rule: like
`heatmap_respond`, but the drone keeps a focus intruder and flies over the
middle of the focus plus every other intruder it is responsible for, has in
view, and that fits in 80% of the camera radius together with it. One that
walks off is let go and the drone stays with the focus.

`city`, 4 drones, 5 intruders, 800 ticks, 10 episodes. P3 is the 800k
checkpoint, trained without the confirmation or the new terms, so the second
block shows what the rule alone changes for a policy that never learnt it:

| Handoff rule | Policy | Tracked | Releases | Handoffs | keep 1+ | kept | recv view | no gap | bounced |
|---|---|---|---|---|---|---|---|---|---|
| no confirmation | heatmap_respond | 77% | 0.2 | 7.0 | 100% | 92% | 96% | 100% | 9% |
| | heatmap_group | 80% | 0.2 | 7.9 | 96% | 87% | 95% | 100% | 15% |
| | P3 | 61% | 1.4 | 2.3 | 83% | 72% | 62% | 51% | 8% |
| confirmation 10 | heatmap_respond | 74% | 0.4 | 5.6 | 90% | 86% | 96% | 100% | 12% |
| | heatmap_group | 76% | 0.0 | 5.5 | 90% | 85% | 97% | 100% | 8% |
| | P3 | 62% | 1.8 | 1.3 | 81% | 71% | 65% | 75% | 0% |

The confirmation filters out the bad handoffs: P3 makes half as many, with no
bounces, and somebody keeps the intruder in view right after 75% of them
instead of 51%. The receiver still holds it only 65% of the time, because the
policy was not trained to follow up; that needs retraining with the new
terms. `heatmap_group` tracks a bit more than `heatmap_respond` and drops
nothing, but groups are rare (3 to 4 per episode, so 30 to 40 events in these
runs) and on `keep 1+` / `kept` the two are within noise of each other.

**P4** (`runs/anomalies_keep*`) is P3's setup retrained with confirmation 10
and the keep / release terms, three seeds (0 locally, 1 and 2 on the
university VM), checkpoints every 100k. The 1.4M checkpoint was picked on
seed 0 among 1.2M / 1.3M / 1.4M and then used unchanged for seeds 1 and 2.
Same scenario, 30 episodes per seed, mean ± std over seeds:

| Detected | Reported | Tracked | Idleness | Blocked | Releases | keep 1+ | kept | recv view | no gap |
|---|---|---|---|---|---|---|---|---|---|
| 96.6 ± 1.5% | 75.5 ± 8.0% | 59.1 ± 1.2% | 46.6 ± 2.4 | 13.7 ± 7.7% | 1.33 ± 0.15 | 89.7 ± 5.1% | 74.3 ± 4.0% | 89.0 ± 1.7% | 84.7 ± 6.7% |

Against P3 under the same rule, the receiver now follows up (65% to 89%) and
fewer intruders are dropped; detection, tracked share and reports stay the
same, and idleness goes from 34 to 47. Seed 1 is blocked by buildings 23% of
the time against 9-10% for the other two. None of the seeds shows P3's late
collapse.

Re-evaluated on the VM (`runs/vm_evals/`, 30 episodes, same seeds for every
policy) the city numbers move by a point or two. Without retraining, P4 works
on `clean` (same 500x500 size, no obstacles: 98% detected, 90% reported,
idleness 46, intrusion 3%) but not on `scattered_islands` (1200x600, spawn on
an edge): it explores 57 ± 24% and detects 46% against ~96% / 67% for the
scripted baselines, so what it learnt is tied to the training map's scale.
Distance per drone in city: P4 3772 ± 396, P3 4186, heatmap_respond 3062.

`evaluate.py` also reports `distance`, the path flown per drone per episode
(a proxy for energy, since there is no speed cost), and takes
`--handoff-confirm` to replay a model under a different confirmation than the
one it was trained with.

**Compatibility.** `SwarmConfig(anomalies=None)` removes everything above and
gives the 288-number observation. `config_from_dict` loads runs saved before
this existed with anomalies off, so old models keep working in `watch.py` and
`evaluate.py`. Runs saved before the handoff confirmation and the `keep` /
`release` terms load with `handoff_confirm=0` and both weights at 0, the rules
they were trained with. None of them changes the observation.

## 5. Differences from Elixir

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
| Walkers, intruders and a base station | the anomaly half of the thesis task (section 4) | `anomalies=None` |
| Baselines pick a new target when a drone blocks them | Elixir agents never block each other, so the ports would deadlock | not needed with radius 0 |
| Baselines fly at the best camera altitude | a 2D algorithm has no altitude rule; this is the fairest one | n/a |
| Cells under buildings don't count | there is no ground there to watch | n/a |
| Float positions | continuous actions; grid and collision rules don't change | n/a |

## 6. Results so far

`city`, 4 drones, 800 ticks, 3 episodes, same seeds, anomalies off
(`scripts/evaluate.py`). The PPO model was trained before anomalies existed:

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

## 7. Pending

* The first policy trained with anomalies (`runs/anomalies_city`, before the
  handoff rule) detects every intruder fastest but does not chase them: 35%
  tracked, against 20% for the patrol-only model flown blind to them.
* The second (`runs/anomalies_handoff`, 1.5M steps, 5 intruders, tracking
  weight 2.5) tracks 52% against 77% for `heatmap_respond` in the same
  setting. It holds on to the intruder it sees but still does not head for a
  far one it is in charge of (it moves toward it 38% of the ticks, the same as
  the first model), and fewer reports reach the base (86%). Flat after ~400k
  steps.
* Port PSO, ACO and GWO (`particle_swarm.ex`, `ant_colony.ex`, `grey_wolf.ex`).
* Run the policy inside the Elixir simulator. `elixir/swarm_policy` already runs
  the exported P4 (seed 0, 1.4M) through Ortex: on 9600 observations recorded
  in Python (`scripts/export_parity_set.py`, 3 episodes on city) it matches
  SB3 to 1.0e-6, at about 50 us per decision for one drone or 12 us per drone
  in a batch of 4 (`mix run bench/latency.exs`). `SwarmPolicy.Algorithm` has
  the `Simulator.Algorithm` callbacks. What is missing is building the
  307-value observation in Elixir: the simulator is 2D, without altitude,
  roofs, camera band or intruders, and with radio range 50, so the observation
  is still fed from Python.
* Identifiers are read from any altitude in the camera band; a real reader
  would need a shorter range. Walkers do not react to the drones.
* Walls collide with the drone's centre, not its sphere.
* If observation normalisation (`VecNormalize`) is ever added, its statistics
  must be exported too, or Elixir will feed the model different numbers.
* The reward weights and the familiarity half-life have not had a sensitivity
  study.
