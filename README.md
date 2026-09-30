# tesis-rl-env

A simulator where a swarm of drones learns to patrol a map, used for an
undergraduate thesis at Universidad de los Andes. The drones learn with
reinforcement learning (PPO), explore the map first, then split it into zones
and keep watching their own zone.

This README starts from the basics and gets more technical as it goes. You
only need to read as far as you need.

Contents

1. [The three folders of the thesis](#1-the-three-folders-of-the-thesis)
2. [Quick start](#2-quick-start)
3. [Basic ideas](#3-basic-ideas)
4. [What happens in one tick](#4-what-happens-in-one-tick)
5. [The world](#5-the-world)
6. [What a drone sees](#6-what-a-drone-sees)
7. [The reward](#7-the-reward)
8. [The radio](#8-the-radio)
9. [How the drones learn](#9-how-the-drones-learn)
10. [Baselines](#10-baselines)
11. [Results so far](#11-results-so-far)
12. [Watching a simulation](#12-watching-a-simulation)
13. [From Python to Elixir](#13-from-python-to-elixir)
14. [Code map](#14-code-map)
15. [Configuration reference](#15-configuration-reference)
16. [Tests](#16-tests)
17. [Troubleshooting](#17-troubleshooting)
18. [Limitations and next steps](#18-limitations-and-next-steps)

---

## 1. The three folders of the thesis

| Folder | What it is | Language |
|---|---|---|
| `Tesis/` | A fork of FLAGlab's [Elixir Swarm Simulator](https://github.com/FLAGlab/Elixir-Swarm-Simulator): a web app where each drone is an Elixir process running a classical algorithm (random walk, PSO, ACO...). This is the reference for how things should behave, and where the trained policy will eventually run. | Elixir / Phoenix |
| `tesis-rl-env/` (this repo) | A Python copy of that simulator, extended to 3D, where the drones are trained. | Python |
| `TesisDoc/` | The thesis proposal, in LaTeX. | LaTeX (Spanish) |

Why two simulators? Training a reinforcement learning policy needs millions of
simulated steps and mature libraries (Gymnasium, Stable-Baselines3, PyTorch),
which live in Python. The Elixir simulator runs every drone as its own process
with its own timer, which is great for a live web demo but hard to use for
training. So the plan is:

```mermaid
flowchart LR
    A["Elixir simulator<br/>(Tesis/)"] -- "maps, rules and algorithms copied" --> B["Python environment<br/>(tesis-rl-env/)"]
    B -- "train with PPO" --> C["trained policy<br/>(model.zip)"]
    C -- "export" --> D["ONNX file"]
    D -- "load with Ortex (pending)" --> A
```

Everything up to the ONNX file works today. Running it inside Elixir is still
to do.

## 2. Quick start

You need Python 3.10 or newer. These commands are for Windows PowerShell,
run from the `tesis-rl-env` folder.

```powershell
# one time: create the virtual environment and install the package
python -m venv .venv --system-site-packages
.\.venv\Scripts\python -m pip install -e ".[train,export,render,dev]"

# every new terminal: activate it (the prompt then shows "(.venv)")
.\.venv\Scripts\Activate.ps1
```

`--system-site-packages` lets the venv reuse big packages that are already
installed (like PyTorch from Anaconda) instead of downloading them again. In
cmd the activate command is `.venv\Scripts\activate`; on Linux/macOS it is
`source .venv/bin/activate`.

Then:

```powershell
python -m pytest                                           # run the tests (about 30 s)
python scripts\watch.py                                    # watch a classical algorithm fly
python scripts\watch.py --model runs\patrol_city\model.zip # watch the trained drones
python scripts\evaluate.py --model runs\patrol_city\model.zip   # compare against baselines
python scripts\train_ppo.py --map city --n-drones 4 --timesteps 600000 --max-ticks 800 --run-name my_run
python scripts\export_onnx.py --model runs\my_run\model.zip
```

Training 600,000 steps takes about 16 minutes on a normal CPU. The `runs/`
folder is not in git; every training run creates `runs/<name>/` with the
model, its settings (`config.json`) and TensorBoard logs.

## 3. Basic ideas

**Tick.** The simulation advances in steps called ticks. In each tick every
drone picks a move, everything moves, and then the drones look at the ground.
An episode is a fixed number of ticks (800 or 1000), after which the world
resets.

**Map.** A rectangle, for example 500 x 500 units, with buildings. Buildings
are polygons (as in the Elixir simulator) extruded upwards to a height, so they
are 3D blocks. The map also has a ceiling (300 outdoors) that drones can't fly
above.

**Cells.** For bookkeeping the ground is split into 20 x 20 squares called
cells. A 500 x 500 map has 26 x 26 cells.

**Drone.** A small sphere (radius 5) that moves in 3D. It can move at most 5
units per tick in each axis.

**Camera.** Each drone looks straight down. The higher it flies, the bigger the
circle of ground it sees, but above altitude 120 or below 10 the image is
useless and it sees nothing. So the best altitude is 120, where it sees a
circle of radius 120.

**Idleness.** For every cell: how many ticks since any drone last saw it.
It grows by one every tick and drops to zero when a camera sees the cell.
Low idleness everywhere means the map is well patrolled.

**Territory.** Each drone remembers how much it has watched each cell lately
("familiarity"). A cell belongs to the drone that has watched it most. This is
how the swarm splits the map into zones.

**Reinforcement learning (RL).** Instead of programming the drones' behaviour,
we give each drone a score (the *reward*) after every tick, and let a learning
algorithm figure out which actions lead to a high total score. The part that
decides actions is called the *policy*; here it is a small neural network. The
algorithm we use is PPO (Proximal Policy Optimization), a standard, stable
choice.

**Observation.** The numbers a drone gets as input each tick: its position,
what it knows about nearby ground, where the other drones are. The drone only
knows local things, like a real drone would, and like the Elixir algorithms.

**Action.** The drone's output each tick: three numbers between -1 and 1, the
velocity along x, y and z.

## 4. What happens in one tick

```mermaid
flowchart TD
    A["Each drone builds its observation"] --> B["The policy picks an action for each drone"]
    B --> C["Move: walls first (slide if blocked),<br/>then drone-to-drone collisions"]
    C --> D["Every cell's idleness goes up by 1"]
    D --> E["Cameras look down: score what was seen,<br/>then reset those cells and update territory"]
    E --> F["Radio: drones in range swap what they know"]
    F --> G["Rewards and metrics for this tick"]
```

In code this is `SwarmWorld.step()` in `src/swarm_env/world.py`:
`_move()`, then `coverage.age()`, then `_sense()`, then `_communicate()`, then
`_combine_rewards()`.

## 5. The world

### Maps

The seven maps of the Elixir simulator, with the same sizes, spawn points and
polygons (a test checks this against the Elixir files):

| Map | Size | Buildings | Notes |
|---|---|---|---|
| `clean` | 500 x 500 | 0 | empty |
| `big_clean` | 1000 x 500 | 0 | empty |
| `city` | 500 x 500 | 8 | blocks around an open centre; the main training map |
| `square_obstacle` | 1000 x 500 | 1 | one big block in the middle |
| `maze_corridors` | 1200 x 600 | 18 | staggered blocks forming corridors |
| `indoor_rooms` | 1200 x 600 | 52 | ten rooms off a hallway; walls reach the ceiling (60) |
| `scattered_islands` | 1200 x 600 | 12 | irregular shapes |

### Building heights

Every episode, each outdoor building gets a random height between 30 and 180.
Some are below the camera limit (120), so a drone can fly over them while
still scanning; others are taller, so the drone has to go around, or climb and
lose its camera for a while. Random heights stop the policy from memorising one
city layout. Indoor walls are always infinite.

### Collisions

* **With buildings.** If a move would enter a building, the drone keeps the
  part of the move that is still possible: it slides along the wall, or only
  climbs. It still gets a small penalty. (The Elixir simulator cancels the whole
  move; here that made trained drones get stuck pushing a wall forever, see
  [section 11](#11-results-so-far).)
* **With other drones.** Two drones can never be closer than 10 (two radii).
  The check covers the whole movement during the tick, not just where the drones
  end up, so two drones can't pass through each other. A drone whose move would
  break this rule is stopped and penalised.

### Start of an episode

In Elixir all drones start on the same point. Spheres can't do that, so here
they start in a small grid around the map's spawn point, 15 units apart.

## 6. What a drone sees

One list of 288 numbers, all between -1 and 1:

| Part | Numbers | Meaning |
|---|---|---|
| position | 3 | where it is, scaled to the map |
| velocity | 3 | how it moved last tick |
| contact | 2 | was the last move blocked by a building? by a drone? |
| camera | 3 | how wide it sees now, whether it is inside the camera band, how far from the best altitude |
| unexplored | 49 | 7x7 window around the drone: which ground nobody has seen yet |
| own territory | 49 | 7x7 window: which ground it thinks is its own |
| others' territory | 49 | 7x7 window: which ground it thinks belongs to other drones |
| idleness | 49 | 7x7 window: how stale the ground is |
| skyline | 49 | 7x7 window: building heights compared to its own altitude |
| neighbours | 32 | the 4 nearest drones it knows about, 8 numbers each |

Each window square covers 2 x 2 cells, so the window spans 280 x 280 units
around the drone. For each neighbour the drone gets: the direction to it, the
distance measured three ways (relative to the map, to the radio range and to
touching), how old that information is, and whether the slot is used.

Everything here is what that drone *believes*, built from its own camera and
what it heard over the radio, not the real state of the world.

## 7. The reward

After every tick each drone gets:

| Term | Weight | Paid for |
|---|---|---|
| exploration | +1.0 | seeing ground nobody in the swarm has seen yet |
| territory | +0.5 | seeing its own ground |
| territory patrol | +1.0 | seeing its own ground, more the longer that ground had gone unwatched |
| intrusion | -0.5 | seeing another drone's ground |
| drone collision | -1.0 | its move was stopped by another drone |
| building collision | -0.5 | its move hit a building |

Each term is scaled so that 1.0 means "the best possible tick". Exploration is
divided by the number of new cells a drone uncovers per tick at full speed, and
the other camera terms by the number of cells in a full camera circle. If two
drones discover the same new cell at the same time, they split the credit.

How this produces the behaviour we want:

1. **Explore.** At the start almost everything is unexplored, so exploration
   dominates and the drones spread out over the whole map.
2. **Settle.** Once the map is known, exploration pays nothing. What is left
   pays for watching one's own zone and charges for watching someone else's, so
   the drones split the map and stay in their zones.
3. **Keep patrolling.** A drone hovering in one spot keeps seeing cells it saw
   one tick ago, which pays no patrol reward. Moving around its zone reaches
   cells that have been unwatched for a while, which pays. So settled drones
   keep sweeping their zone instead of freezing.

Nobody programs the switch between phases; it happens on its own when the map
runs out of unexplored ground. The code is `SwarmWorld._score_sightings()`.

There are also optional terms, off by default: a constant per-tick cost, an
altitude (energy) cost, a penalty for the whole map's average idleness, and the
original "refresh any stale cell" reward kept for comparison.

## 8. The radio

Each drone keeps a table with one row for every drone in the swarm: where that
drone was last seen, a copy of its territory, and how old that news is.

Every tick:

1. all rows get one tick older;
2. each drone writes its own row with fresh data;
3. drones closer than 150 swap tables and keep the newer row for each drone;
4. they also merge what they know about idleness (lowest value wins) and about
   explored ground (seen by anyone counts as seen).

News moves one drone per tick, so a drone can know roughly where the whole swarm
is even if most drones are out of range, and it knows how old each position is.
This follows the Elixir simulator's `CommunicationRelay` and `KnowledgeStore`,
which only reach direct neighbours within 50.

## 9. How the drones learn

### One brain, many drones

All drones share one neural network (the policy). Each drone feeds it its own
288 observation numbers and gets back its own 3 action numbers. They behave
differently because they see different things, not because they have different
brains. For training, each drone counts as a separate environment running in
parallel (`SwarmPatrolVecEnv` in `vec_env.py`), so 4 drones give 4 streams of
experience at once.

This has three advantages: a drone only uses local information (like in
Elixir), the network does not depend on the number of drones (train with 4, fly
with 10), and the trained model is exactly one drone's decision rule, which is
what an Elixir algorithm module needs.

### The network

Two small networks, the Stable-Baselines3 default for PPO:

* **actor** (the policy): 288 inputs, two hidden layers of 64 neurons, 3
  outputs. The outputs are the centre of a bell curve for each velocity; during
  training the actual action is sampled around that centre, which is how the
  drone tries new things.
* **critic**: same shape but 1 output, its guess of how much reward is still to
  come from the current situation. It is only used during training, to judge
  whether an action turned out better or worse than expected.

About 45,000 numbers (weights) in total.

### The training loop (PPO)

1. **Play.** With the current network, run 1024 ticks per drone and record every
   observation, action and reward (4096 examples with 4 drones).
2. **Judge.** For each action, compute its *advantage*: did things go better or
   worse than the critic expected? Future rewards count too, discounted by 0.995
   per tick, so a drone can learn that a small cost now leads to more reward
   later.
3. **Improve.** Adjust the network so that actions with positive advantage
   become more likely and ones with negative advantage less likely. PPO limits
   each change (by about 20%) so one lucky or unlucky batch can't undo what was
   learned. The critic is also trained to predict better.
4. Repeat. 600,000 steps is about 147 rounds of play-judge-improve.

Settings (defaults of `scripts/train_ppo.py`):

| Setting | Value | What it does |
|---|---|---|
| `--n-steps` | 1024 | ticks recorded per drone before each update |
| `--batch-size` | 256 | examples per gradient step |
| `--n-epochs` | 10 | passes over the recorded data per update |
| `--learning-rate` | 0.0003 | size of each update |
| `--gamma` | 0.995 | how much future rewards count |
| `--gae-lambda` | 0.95 | smoothing when estimating the advantage |
| `--ent-coef` | 0.005 | small bonus for keeping actions varied |

When you watch or evaluate a trained model, the drones use the centre of the
bell curve (no randomness) unless you pass `--stochastic`. After training the
network is frozen: it does not keep learning while you watch it.

## 10. Baselines

Classical algorithms ported from the Elixir simulator, used to compare against
the trained policy. All of them fly at the best camera altitude.

| Name | Behaviour |
|---|---|
| `static` | never moves |
| `hover` | stays in place, only climbs to altitude 120 |
| `random_walk` | random step every tick |
| `aim_random_walk` | flies to a random point, then picks another |
| `heatmap_walk` | flies to the stalest cell it knows about nearby |

PSO, ACO and GWO exist in the Elixir simulator but are not ported yet.

## 11. Results so far

Map `city`, 4 drones, 800 ticks, 3 episodes with the same seeds
(`scripts/evaluate.py`). "Late" means the last quarter of the episode.

| Policy | Explored | Late intrusion | Late speed | Mean idleness | Drone collisions |
|---|---|---|---|---|---|
| hover | 18% | 71% | 0.0 | 143 | 0% |
| random_walk | 54% | 48% | 3.8 | 108 | 1.2% |
| aim_random_walk | 100% | 51% | 4.9 | 43 | 0.5% |
| heatmap_walk | 100% | 58% | 4.4 | 53 | 0.8% |
| **PPO** (`runs/patrol_city`) | **100%** | **5%** | 7.6 | **10** | **0%** |

The trained drones explore the whole map, stay out of each other's zones (5%
intrusion against about 50% for the classical algorithms), keep the map about
four times fresher than the best baseline, and never collide with each other.

Is it really learning? The same network before training explores 6% of the map,
and random actions reach 30%. The training curve rises from about 90 to 850
reward per drone per episode and flattens after about 300,000 steps.

Problems found and fixed along the way:

* A reward that was too small compared to the collision penalty taught the
  drones to fly above every roof and stop patrolling.
* Without the patrol term, settled drones froze in place.
* When a blocked move was cancelled, drones got stuck against walls for up to
  700 of 800 ticks. That is why moves now slide along walls and the observation
  has the "contact" flags.

Open problem: the drones fly almost at full speed all the time (top speed is
about 8.7). Nothing in the reward charges for speed, and sweeping faster
refreshes more ground. Adding a small speed or energy cost is the next step.

More detail, and the reasoning behind each design choice, in
[`docs/design.md`](docs/design.md).

## 12. Watching a simulation

```powershell
python scripts\watch.py                                          # heatmap_walk on city
python scripts\watch.py --policy aim_random_walk --map scattered_islands --n-drones 6
python scripts\watch.py --model runs\patrol_city\model.zip
python scripts\watch.py --model runs\patrol_city\model.zip --map maze_corridors   # a map it never trained on
python scripts\watch.py --model runs\patrol_city\model.zip --save out.gif         # save a GIF instead
```

The window has three panels:

* **Top-down map.** Each cell has the colour of the drone that owns it; black
  is unexplored and light grey is explored but unowned. Also shown: buildings
  (darker means taller), each drone's camera circle, and dotted lines between
  drones in radio range. A red outline means the drone's last move was blocked.
  `--view idleness` shows how stale each cell is instead.
* **3D view.** Buildings at their real heights and drones at their real
  altitude. The dashed green line marks the camera limit (120). Drag to rotate.
* **Curves.** Explored and claimed share of the map, and mean speed, over the
  episode.

Keys: `space` pauses, `up`/`down` change the speed, `n` jumps to the next
episode. `--layout top` hides the 3D and curves and runs much faster.

## 13. From Python to Elixir

`scripts/export_onnx.py` saves the trained actor as an ONNX file, a standard
format for neural networks. The file takes 288 numbers in and gives 3 numbers
out, the same as in Python, and the script checks that it gives the same
answers as the original model (difference around 0.0000001).

The plan in Elixir is to load it with [Ortex](https://github.com/elixir-nx/ortex)
(`Ortex.load/1`, `Ortex.run/2`) inside a new algorithm module, so the trained
policy plugs into the simulator the same way PSO or random walk do. For that,
Elixir will also have to build the same 288-number observation. This part is
not done yet.

## 14. Code map

```
src/swarm_env/
  world.py          the simulation: movement, collisions, cameras, territory, radio, reward
  coverage.py       the cell grid, idleness, and the camera model
  observations.py   builds the 288 numbers each drone sees
  geometry.py       polygon and collision math (ported from Elixir's Geometry helper)
  maps/             map data (base.py) and the seven maps (impl.py)
  baselines/        the classical algorithms
  env.py            Gymnasium env controlling one drone (the others fly a baseline)
  vec_env.py        training env: every drone is one sub-environment
  rollout.py        one interface to fly the swarm with a baseline or a trained model
  render.py         the matplotlib panels used by watch.py
scripts/
  train_ppo.py      train
  evaluate.py       compare policies
  watch.py          visualise, or save a GIF
  export_onnx.py    export for Elixir
tests/              automated tests
docs/design.md      design decisions and the evidence behind them
```

To use the environment from your own Python code:

```python
import gymnasium as gym
import swarm_env                     # registers "SwarmPatrol3D-v0"

env = gym.make("SwarmPatrol3D-v0", map="city", n_drones=4)
observation, info = env.reset(seed=0)
observation, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

Or work with the world directly:

```python
from swarm_env import SwarmWorld, SwarmConfig
from swarm_env.rollout import make_actor

world = SwarmWorld(SwarmConfig(map="city", n_drones=4, max_ticks=800))
actor = make_actor(world, "heatmap_walk", seed=0)   # or "ppo" with model_path=...
world.reset(seed=0)
while not world.truncated:
    rewards, metrics = world.step(actor(world))
print(metrics)
```

## 15. Configuration reference

Everything about a scenario lives in `SwarmConfig` (`world.py`). The main
fields and their defaults:

| Field | Default | Meaning |
|---|---|---|
| `map` | `"city"` | map name, or a `MapParams` object |
| `n_drones` | 4 | swarm size |
| `max_ticks` | 1000 | episode length |
| `max_step` | 5 | max movement per tick and axis |
| `drone_radius` | 5 | sphere radius (0 = Elixir-style points) |
| `comm_radius` | 150 | radio range (Elixir uses 50) |
| `cell_size` | 20 | size of a grid cell |
| `familiarity_decay` | 0.995 | how fast a drone forgets a cell (half-life about 140 ticks) |
| `claim_threshold` | 0.5 | familiarity needed to own a cell |
| `random_building_heights` | True | redraw roofs every episode |
| `building_height_range` | (30, 180) | range for those roofs |
| `wall_sliding` | True | slide along walls instead of stopping (False = Elixir rule) |
| `communication` | True | turn the radio on or off |
| `local_belief` | True | False lets drones see the true world (for experiments only) |
| `sensor` | band 10 to 120, 90 degree view | the camera (`SensorSpec` in `coverage.py`) |
| `rewards` | see section 7 | the reward weights (`RewardWeights`) |

Most of these are also flags of `train_ppo.py` (run it with `--help`).

## 16. Tests

```powershell
python -m pytest
```

About 200 tests, in `tests/`. Besides the usual checks, some of them protect
the important properties:

* the maps match the Elixir files (`test_maps.py`);
* with infinite walls, collisions follow the Elixir rule exactly (`test_geometry.py`);
* drones never overlap, even in a crowd (`test_world.py`);
* news travels one hop per tick over the radio (`test_world.py`);
* the reward ranks "sweep your zone" above "freeze" above "roam everywhere" (`test_world.py`);
* hiding above the roofs earns nothing (`test_world.py`).

## 17. Troubleshooting

| Problem | Cause and fix |
|---|---|
| `ModuleNotFoundError: No module named 'swarm_env'` | You are using the system Python instead of the venv. Activate it, or run `.\.venv\Scripts\python ...`. |
| `.venv\Scripts\activate: The module '.venv' could not be loaded` | That is PowerShell. Use `.\.venv\Scripts\Activate.ps1`, from inside `tesis-rl-env`. |
| `expects 286 observation values but this scenario produces 288` | The model was trained with an older version of the observation. Train a new one. |
| `OMP: Error #15` | Two copies of OpenMP (numpy and torch) on Windows/Anaconda. The package already works around it; if you write your own script, `import swarm_env` before `numpy`. |
| Training stops halfway | If it was started from a tool that stops background jobs when memory runs low, run it from your own terminal and close heavy programs. |

## 18. Limitations and next steps

* Drones fly at full speed all the time; a speed cost is the next thing to try.
* Anomalies (things to detect and respond to, the second half of the thesis
  question) are not modelled yet.
* PSO, ACO and GWO are not ported to Python yet.
* The trained model does not run inside Elixir yet.
* Walls collide with a drone's centre, not its whole sphere.
* Drones know the building layout in advance, like the Elixir algorithms.
* No real flight physics: a drone is a moving sphere, not an aircraft.
* The reward weights were chosen by reasoning and scripted checks, not by a
  systematic search.
