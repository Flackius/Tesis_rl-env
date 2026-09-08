# swarm-env — 3D drone swarm patrol for RL

A Gymnasium environment that replicates the semantics of [FLAGlab's Elixir Swarm
Simulator](https://github.com/FLAGlab/Elixir-Swarm-Simulator) in 3D — point
agents, parameterizable maps, local-information-only algorithms — and turns it
into a **patrol task** trainable with PPO (Stable-Baselines3).

Undergraduate thesis project. The trained policy is exported to ONNX and run
back inside the Elixir simulator through Ortex; training never happens in Elixir.

## What it models

| | Elixir simulator | This environment |
|---|---|---|
| Agent | `PointAgent`, position `%{x, y}` | point drone, position `(x, y, z)` |
| Map | `width × height`, polygon structures | `width × height × ceiling`, polygons **extruded to a roof height** |
| Movement | algorithm returns the next position | continuous velocity command in `[-1, 1]³` |
| Collision | move rejected, drone stays put | same rule, now clipped to the part of the path flown below the roof |
| Sensing | `ProximityDetector`, radius 50 | same radius, measured in 3D |
| Comms | `CommunicationRelay` + `KnowledgeStore` | neighbours merge idleness beliefs, fresher value wins |
| Scheduling | independent 30 ms timers per process | one synchronous tick (needed for reproducible RL) |
| Task | find the objective | patrol: keep ground idleness low |

Map footprints, spawn points and polygons are copied verbatim from
`lib/simulator/maps/impl/*.ex`; `tests/test_maps.py` asserts the parity, so a
drift from the simulator fails the suite.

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
python scripts/export_onnx.py --model runs/.../model.zip
```

`evaluate.py` compares the policy against the baselines on the same seeds and
prints the patrol metrics; `--render out/frames` writes PNG frames of the run.

## Spaces

**Action** — `Box(-1, 1, (3,))`, a velocity command scaled by
`(max_step, max_step, max_vertical_step)`; the default `max_step` of 5 matches
the Elixir algorithms' step size.

**Observation** — one flat `Box(-1, 1, (123,))` vector, all local:

| block | size | meaning |
|---|---|---|
| `position` | 3 | own position mapped from the flyable box to `[-1, 1]` |
| `velocity` | 3 | last realised displacement, in units of the max step |
| `camera` | 3 | sweep width, in-band flag, signed distance to the best altitude |
| `idleness_patch` | 49 | egocentric 7×7 view of how stale the ground is |
| `skyline_patch` | 49 | egocentric 7×7 view of obstacle heights, relative to own altitude |
| `neighbors` | 16 | 4 nearest neighbours: relative `(dx, dy, dz)` + presence flag |

Patches pool `patch_stride × patch_stride` cells per entry, so a 7×7 window
covers 14×14 cells (280×280 map units by default). Sizes are configurable via
`ObservationSpec`; `env.observation_layout()` prints the exact byte layout.

## Reward

Per drone, per tick:

```
reward = w_coverage · (Σ_cells idleness_before / n_refreshers) / cells_per_scan
       − w_collision · blocked
       − w_step  −  w_altitude_energy · (z / ceiling)
       − w_global_idleness · mean_normalised_idleness
```

Refreshing ground pays in proportion to how long it went unobserved, so the
policy is pushed to sweep *and* to come back. Cells seen by several drones on
the same tick split the credit, which prices out clustering. Dividing by the
size of a full sweep puts the coverage term near **1 per tick for a competent
patrol** (the baselines score 1.1), which is what makes the other weights
readable: a collision costs half a good tick. Only `coverage` and `collision`
are on by default; the rest are there for ablations.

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

The pipeline is validated end to end. A 150k-step smoke run (4 minutes on CPU,
`--map city --n-drones 4 --max-ticks 500`) already learns the cruise altitude on
its own — no term tells it where to fly, it finds the scanning band from the
coverage reward alone:

```
policy              mean idleness  final idleness  coverage  mean alt    reward
random_walk                 110.1           124.9     42.4%     120.0    967.27
aim_random_walk              33.3            34.7     99.6%     120.0   2415.29
heatmap_walk                 43.5            71.1     99.9%     120.0   2223.52
ppo (150k steps)             70.9            68.1     87.4%     118.1   1900.68
```

The baselines are pinned at 120 by construction; PPO's 118.1 is learned.
Beating the classical baselines is the next milestone and needs a real training
budget, not a smoke run.

## Maps

`clean`, `big_clean`, `city`, `square_obstacle`, `maze_corridors`,
`indoor_rooms`, `scattered_islands` — the seven from the Elixir registry.
Roof heights are the only free parameters the 3D port adds; they live as module
constants in `src/swarm_env/maps/impl.py` so experiments can vary them.

## Layout

```
src/swarm_env/
  geometry.py      3D port of Simulator.Algorithms.Helpers.Geometry
  maps/            MapParams, Structure, the seven ported maps
  coverage.py      idleness grid + the altitude-dependent camera model
  world.py         SwarmWorld: movement, sensing, comms, reward
  observations.py  the local observation vector
  env.py           Gymnasium env (one learner + a classical swarm)
  vec_env.py       SB3 VecEnv (drone = sub-environment, shared world)
  baselines/       classical policies ported from the Elixir algorithms
  render.py        top-down matplotlib renderer
scripts/           train, evaluate, export to ONNX
tests/             141 tests, including parity with the Elixir semantics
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
