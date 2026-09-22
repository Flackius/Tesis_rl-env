# swarm-env — 3D drone swarm patrol for RL

A Gymnasium environment that replicates the semantics of [FLAGlab's Elixir Swarm
Simulator](https://github.com/FLAGlab/Elixir-Swarm-Simulator) in 3D —
parameterizable maps, local-information-only algorithms, range-limited
communication — and turns it into a **territorial patrol task** trainable with
PPO (Stable-Baselines3): the swarm explores the whole map, then splits it into
sub-zones and each drone keeps to its own.

Undergraduate thesis project. The trained policy is exported to ONNX and run
back inside the Elixir simulator through Ortex; training never happens in Elixir.

## What it models

| | Elixir simulator | This environment |
|---|---|---|
| Agent | `PointAgent`, a point `%{x, y}` | a **sphere** of radius 5 at `(x, y, z)` |
| Map | `width × height`, polygon structures | `width × height × ceiling`, polygons **extruded to a roof height**, drawn at random each episode |
| Movement | algorithm returns the next position | continuous velocity command in `[-1, 1]³` |
| Collision with walls | move rejected, drone stays put | the drone slides along the wall (keeps the part of the move that is free); tested only on the path flown below the roof |
| Collision between drones | none (points overlap) | move rejected if two spheres would touch at any moment of the tick |
| Spawn | every agent on one point | tight formation around the spawn point |
| Comms | `CommunicationRelay` within radius 50 + `KnowledgeStore` | gossip within `comm_radius` (150): tables of last known position and territory of every drone, relayed hop by hop, fresher entry wins |
| Scheduling | independent 30 ms timers per process | one synchronous tick (needed for reproducible RL) |
| Task | find the objective | explore, then patrol an own sub-zone |

Map footprints, spawn points and polygons are copied verbatim from
`lib/simulator/maps/impl/*.ex`; `tests/test_maps.py` asserts the parity, so a
drift from the simulator fails the suite. Every extension above has a switch
back to the Elixir behaviour: `drone_radius=0, spawn_spacing=0` gives
overlapping point agents on one spawn point, `comm_radius=50` the Elixir radio,
`random_building_heights=False` the fixed per-map roofs, `wall_sliding=False`
the reject-the-whole-move collision rule.

### Why altitude matters

Each drone carries a downward camera with a fixed field of view, so the ground
disc it observes has radius `r(z) = z · tan(fov/2)` — climbing widens the sweep.
But the image only resolves usable detail inside an altitude band
`[min_scan_altitude, max_scan_altitude]`, so there is an optimal cruise height,
and climbing over a building to avoid it costs coverage on the way. Outdoor
buildings have finite roofs and can be overflown; the `indoor_rooms` walls reach
every altitude, so indoors the task stays a 2D navigation problem.

## Install

```bash
python -m venv .venv --system-site-packages
.venv/Scripts/python -m pip install -e ".[train,export,render,dev]"   # Windows
# .venv/bin/python -m pip install -e ".[train,export,render,dev]"     # Linux/macOS
```

## Use

```python
import gymnasium as gym
import swarm_env  # registers the env id

env = gym.make("SwarmPatrol3D-v0", map="city", n_drones=4)
observation, info = env.reset(seed=0)
observation, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

`SwarmPatrol3D-v0` exposes **one** drone; the rest of the swarm flies a
classical baseline. For training, use the vectorised form where every drone is a
sub-environment of one shared world:

```python
from swarm_env.vec_env import SwarmPatrolVecEnv

venv = SwarmPatrolVecEnv(map="city", n_drones=4)   # num_envs == 4
```

One policy, `n_drones` streams of local experience (parameter sharing). The
swarm size is a scenario parameter, not part of the network shape, so a policy
trained with four drones can fly with ten — and the exported ONNX graph maps one
drone's observation to one drone's action, which is what Ortex needs.

### Scripts

```bash
python scripts/train_ppo.py --map city --n-drones 4 --timesteps 500000
python scripts/evaluate.py  --map city --n-drones 4 --model runs/.../model.zip
python scripts/watch.py     --model runs/.../model.zip
python scripts/export_onnx.py --model runs/.../model.zip
```

`evaluate.py` compares the policy against the baselines on the same seeds and
prints the patrol metrics; `--render out/frames` writes PNG frames of the run.

### Watching the swarm

`watch.py` opens a live window with three linked views of the same tick:

* **top-down** — idleness heat map (dark = just patrolled, bright = stale),
  building footprints, each drone's camera footprint, communication links;
* **3D** — buildings at their real roof heights, drones at their real altitude
  with a drop line to the ground, and the top of the scanning band dashed in
  green; drag with the mouse to rotate;
* **metrics** — mean idleness and coverage over the episode.

```bash
python scripts/watch.py                                             # heatmap_walk on city
python scripts/watch.py --policy aim_random_walk --map scattered_islands --n-drones 6
python scripts/watch.py --model runs/<run>/model.zip                # a trained policy
python scripts/watch.py --model runs/<run>/model.zip --map maze_corridors   # transfer
python scripts/watch.py --model runs/<run>/model.zip --save ppo.gif # record one episode
```

Keys: `space` pause, `up`/`down` speed, `n` next episode. With `--model` the
scenario saved next to the model is reused unless overridden. `--layout top`
drops the 3D and metrics panels and draws much faster. Each finished episode
prints a one-line summary to the terminal.

## Spaces

**Action** — `Box(-1, 1, (3,))`, a velocity command scaled by
`(max_step, max_step, max_vertical_step)`; the default `max_step` of 5 matches
the Elixir algorithms' step size.

**Observation** — one flat `Box(-1, 1, (288,))` vector. Everything in it is
something the drone saw itself or heard over the radio:

| block | size | meaning |
|---|---|---|
| `position` | 3 | own position mapped from the flyable box to `[-1, 1]` |
| `velocity` | 3 | last realised displacement, in units of the max step |
| `contact` | 2 | last move stopped by a building / by another drone |
| `camera` | 3 | sweep width, in-band flag, signed distance to the best altitude |
| `unexplored_patch` | 49 | 7×7 window: share of ground the swarm has not seen yet |
| `own_territory_patch` | 49 | 7×7 window: share of ground the drone believes it owns |
| `others_territory_patch` | 49 | 7×7 window: share of ground it believes other drones own |
| `idleness_patch` | 49 | 7×7 window: how stale the ground is believed to be |
| `skyline_patch` | 49 | 7×7 window: obstacle heights relative to own altitude |
| `neighbors` | 32 | 4 nearest drones from the radio table, 8 values each |

Each neighbour entry holds the direction to where that drone was last heard to
be, its distance at three scales (the whole map, radio range, and body contact —
1 when the spheres touch, 0 beyond three body widths), how old the news is, and
a presence flag. A drone out of radio range is still reported, with stale news.

Patches pool `patch_stride × patch_stride` cells per entry, so a 7×7 window
covers 14×14 cells (280×280 map units by default). Sizes are configurable via
`ObservationSpec`; `env.observation_layout()` prints the exact layout.

## Communication

Every drone keeps a table with one row per drone of the swarm: last known
position, a copy of that drone's territory, and the age of the news. Each tick
the drone refreshes its own row, every other row ages by one, and drones within
`comm_radius` swap tables, keeping for each row whichever report is fresher.
News therefore travels hop by hop: a drone knows roughly where the whole swarm
is, with an explicit age for every piece of information. Maps of idleness and of
explored ground are merged the same way. `communication=False` switches all of
it off for ablations.

## Reward

Per drone, per tick:

```
reward =   w_exploration    · new_cells_seen / frontier_cells
         + w_territory      · own_cells_seen / cells_per_scan
         + w_territory_patrol · Σ_own_cells_seen (ticks unwatched − 1) / cells_per_scan
         − w_intrusion      · other_cells_seen / cells_per_scan
         − w_drone_collision · stopped_by_a_drone
         − w_collision       · stopped_by_a_building
         (+ optional terms, off by default)
```

* **Exploration** (1.0) pays for ground nobody in the swarm has seen yet, shared
  between drones that discover the same cell at once. It is the whole signal at
  the start and fades to zero once the map is known — that is phase one.
* **Territory** (0.5) pays for re-observing ground the drone *owns*: ground it
  has watched more than anyone else lately. Familiarity decays (half-life ~140
  ticks), so a drone only keeps what it keeps looking at. This is the term that
  rewards visiting what is already visited.
* **Territory patrol** (1.0) pays for refreshing one's own ground in proportion
  to how long each cell went unwatched. A hovering drone earns nothing from it —
  what it keeps looking at never goes stale — while a drone sweeping its zone
  earns more the larger the zone it keeps fresh. This is what keeps settled
  drones moving through their sub-zone instead of freezing, and what pulls them
  into ground nobody is watching.
* **Intrusion** (0.5) is the penalty for watching another drone's ground. It is
  what turns "stay where you have been" into "stay in *your* sub-zone" instead
  of the whole swarm piling onto the same spot.
* **Collisions** cost 1.0 against another drone and 0.5 against a building.

Every term is normalised so that 1 means doing it as well as possible for a
tick. Checked with scripted strategies on `city` (4 drones): from the same
explored map with one drone per quadrant, the next 400 ticks earn about
**900–1150** for sweeping a small area around one's post, **530–710** for
freezing in place and **−30–280** for roaming the whole map (5 seeds). Hovering
together from the start is negative. The reward prefers the intended behaviour
and has no shortcut in doing nothing.

The previous whole-map `coverage` reward is kept, at weight 0, for comparison.
Each term's latest value is exposed per drone in `world.reward_terms`.

Episodes never terminate — a patrol has no goal state — they truncate at
`max_ticks`.

## Baselines

Ports of the simulator's own algorithms, all holding the best scanning altitude:
`static`, `hover`, `random_walk`, `aim_random_walk`, `heatmap_walk`.
`heatmap_walk` is the one to beat: it is the Elixir simulator's own
coverage-seeking algorithm, rebuilt on the environment's idleness field.

```
map=city  drones=4  ticks=400  episodes=1

policy              mean idleness  final idleness  max idleness  coverage  blocked  mean alt    reward
random_walk                 109.7           135.4         200.0     34.8%     0.0%     120.0    671.45
aim_random_walk              30.1            31.4         200.0    100.0%     0.0%     120.0   1935.39
heatmap_walk                 35.5            65.7         172.0    100.0%     0.0%     120.0   1768.98
```

## Status

A 400k-step run (`--map city --n-drones 4 --max-ticks 800`, ~11 min on CPU),
profiled over 3 episodes against the roaming baseline:

| ticks | PPO explored | PPO intrusion | PPO speed | aim_random_walk intrusion | aim_random_walk speed |
|---|---|---|---|---|---|
| 0-100 | 86% | 11% | 4.4 | 36% | 5.2 |
| 100-200 | 92% | 1.2% | 2.8 | 49% | 4.9 |
| 400-500 | 92% | 1.2% | 3.1 | 48% | 4.9 |
| 700-800 | 94% | 0.5% | 4.1 | 47% | 4.9 |

The policy learned the partition: after the first 100 ticks each drone keeps to
its own ground (intrusion ~1% vs ~50% for the baseline), with zero drone
collisions. It slows down but does not become static, and leaves ~6% of the map
unexplored. Longer training, or tuning `territory` against `exploration`, are
the next steps.

## Maps

`clean`, `big_clean`, `city`, `square_obstacle`, `maze_corridors`,
`indoor_rooms`, `scattered_islands` — the seven from the Elixir registry.
Every finite roof is redrawn uniformly in `building_height_range` (30–180 by
default) on each reset, so a policy cannot memorise one skyline: some roofs sit
below the top of the scanning band (120) and can be overflown while scanning,
others cannot. `indoor_rooms` keeps infinite walls. The nominal heights in
`src/swarm_env/maps/impl.py` apply with `random_building_heights=False`.

## Layout

```
src/swarm_env/
  geometry.py      3D port of Simulator.Algorithms.Helpers.Geometry
  maps/            MapParams, Structure, the seven ported maps
  coverage.py      idleness grid + the altitude-dependent camera model
  world.py         SwarmWorld: spheres, collisions, gossip, territory, reward
  observations.py  the local observation vector
  env.py           Gymnasium env (one learner + a classical swarm)
  vec_env.py       SB3 VecEnv (drone = sub-environment, shared world)
  baselines/       classical policies ported from the Elixir algorithms
  rollout.py       actors (baseline or trained model) + scenario save/load
  render.py        top-down, 3D and metrics views (matplotlib)
scripts/           train, evaluate, watch, export to ONNX
tests/             201 tests, including parity with the Elixir semantics
```

## Tests

```bash
.venv/Scripts/python -m pytest
```

## Roadmap

- [ ] PSO / ACO / GWO baselines ported from the Elixir simulator
- [ ] Ortex inference path wired back into the Elixir simulator
- [ ] Curriculum over maps and swarm sizes; transfer to unseen maps
- [ ] Ablations: knowledge sharing on/off, finite vs infinite roofs, reward terms
