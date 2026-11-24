# tesis-rl-env

A simulator where a swarm of drones learns to patrol a map, used for an
undergraduate thesis at Universidad de los Andes. The drones learn with
reinforcement learning (PPO), explore the map first, then split it into zones
and keep watching their own zone. People and vehicles walk on the ground; the
ones without a registered identifier are intruders, and the drones have to
find them, follow them and report them to a base station.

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
9. [Anomalies: finding and reporting intruders](#9-anomalies-finding-and-reporting-intruders)
10. [How the drones learn](#10-how-the-drones-learn)
11. [Baselines](#11-baselines)
12. [Results so far](#12-results-so-far)
13. [Watching a simulation](#13-watching-a-simulation)
14. [From Python to Elixir](#14-from-python-to-elixir)
15. [Code map](#15-code-map)
16. [Configuration reference](#16-configuration-reference)
17. [Tests](#17-tests)
18. [Troubleshooting](#18-troubleshooting)
19. [Limitations and next steps](#19-limitations-and-next-steps)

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
python scripts\watch.py --policy heatmap_respond           # ...one that also chases intruders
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

**Walkers and anomalies.** People and vehicles that move on the ground. Each
one may carry an identifier, like a radio tag. Every drone knows the list of
authorized identifiers (the *registry*). A walker whose identifier is missing,
or is not on the list, is an *anomaly*: an intruder.

**Base station.** A fixed radio station at the map's spawn point, standing for
the human operator. An anomaly counts as *reported* once the base hears about
it.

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
    C --> W["Walkers move; intruders arrive or leave"]
    W --> D["Every cell's idleness goes up by 1"]
    D --> E["Cameras look down: score what was seen,<br/>reset those cells, update territory,<br/>read the identifier of every walker in view"]
    E --> F["Radio: drones in range swap what they know,<br/>drones near the base hand in their reports"]
    F --> G["Rewards and metrics for this tick"]
```

In code this is `SwarmWorld.step()` in `src/swarm_env/world.py`:
`_move()`, then `anomalies.step()`, then `coverage.age()`, then `_sense()`,
then `_communicate()`, then `_combine_rewards()`.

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
  [section 12](#12-results-so-far).)
* **With other drones.** Two drones can never be closer than 10 (two radii).
  The check covers the whole movement during the tick, not just where the drones
  end up, so two drones can't pass through each other. A drone whose move would
  break this rule is stopped and penalised.

### Start of an episode

In Elixir all drones start on the same point. Spheres can't do that, so here
they start in a small grid around the map's spawn point, 15 units apart.

## 6. What a drone sees

One list of 307 numbers, all between -1 and 1 (288 with anomalies turned off):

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
| anomalies | 14 | the 2 nearest anomalies it knows about, 7 numbers each |
| base | 5 | where the base station is, and whether it has news to deliver |

Each window square covers 2 x 2 cells, so the window spans 280 x 280 units
around the drone. For each neighbour the drone gets: the direction to it, the
distance measured three ways (relative to the map, to the radio range and to
touching), how old that information is, and whether the slot is used.

For each known anomaly: the direction to where it was last seen, the distance,
whether that spot is inside the drone's camera circle right now, whether
following it is this drone's job (it is the intruder's tracker, see
[section 9](#9-anomalies-finding-and-reporting-intruders)), how old the news
is, and whether the slot is used. The base block has the direction and
distance to the base, whether the drone is in radio range of it, and whether
the drone holds an anomaly report the base has not acknowledged yet.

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
| anomaly detection | +10 | being the first in the swarm to see an intruder (once per intruder) |
| anomaly tracking | +1.0 | every tick, for each intruder it is in charge of and has in view |
| anomaly report | +5 | handing a new intruder report to the base (once per intruder) |

Each term is scaled so that 1.0 means "the best possible tick". Exploration is
divided by the number of new cells a drone uncovers per tick at full speed, and
the other camera terms by the number of cells in a full camera circle. If two
drones discover the same new cell at the same time, they split the credit.
Detection and report bonuses are split the same way. Tracking only pays the
intruder's tracker, so a second drone piling onto it earns nothing.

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

The anomaly terms add a trade-off on top: following an intruder pays 1 per
tick, but the drone stops sweeping its zone. The handoff (section 9) limits how
far that goes: once the drone gets close enough to a neighbour that both see
the intruder, the neighbour takes over and the drone can go home. The policy
has to learn when answering is worth it. This is the "balance coverage
and response" question of the thesis.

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

Anomaly reports use the same radio, described in the next section.

## 9. Anomalies: finding and reporting intruders

### Who is on the ground

Each episode has, by default:

* **3 authorized walkers** (workers, farm vehicles). They carry identifiers
  100, 101 and 102, which are in the registry, and they walk around the whole
  episode.
* **3 intruders.** Each one arrives at a random tick during the first 75% of
  the episode, walks around for 150 to 350 ticks and then leaves. Half of them
  (on average) carry no identifier; the other half carry one that is not in the
  registry, like a cloned or foreign tag. Both kinds are anomalies.

Walkers enter from the map border (intruders) or start anywhere open
(authorized), and walk in straight lines between random open points at 1.5
units per tick, about a third of a drone's speed. They never walk through
buildings.

### Identify, track, report

```mermaid
sequenceDiagram
    participant W as Walker
    participant A as Drone A (sees it)
    participant B as Drone B (relay)
    participant S as Base station
    A->>W: camera covers it, reads its identifier
    Note over A: not in the registry: anomaly.<br/>Write (position, age 0) in its report table
    A->>B: radio (in range)
    B->>S: radio (in range of the base)
    Note over S: anomaly reported
    S->>B: acknowledgement
    B->>A: acknowledgement
    Note over A: news delivered, nothing pending
```

1. **Identify.** When a walker is inside a drone's camera circle, the drone
   reads its identifier and checks the registry. Authorized walkers are only
   counted (`authorized_identified`) and never reported.
2. **Remember.** Each drone keeps a report table: for every anomaly it knows
   about, the last position seen and how old that is. Seeing it again refreshes
   the entry. A drone forgets an anomaly after 100 ticks without news.
3. **Follow.** Each intruder has one *tracker*, the drone in charge of
   following it: the first drone to see it (the nearest one, if several see it
   at once). Only the tracker is paid for keeping it in view. If the tracker
   loses sight of it for 60 ticks, it lets it go and the next drone to see it
   takes over.
4. **Hand over.** When another drone comes so close that its camera also
   covers the intruder (or the intruder walks into its camera), the tracker
   hands the intruder over and can go back to its own zone. Only a drone that
   started seeing the intruder after the tracker took it counts, so drones
   flying together over the same intruder don't pass it around. The drone that
   handed it over cannot take it back for 60 ticks, and a drone that takes an
   intruder keeps it at least 10 ticks.
5. **Share.** Report tables travel over the radio like the drone table: the
   newest report about each anomaly wins, one hop per tick.
6. **Report.** Drones within radio range of the base (150, the same as between
   drones) hand it their reports. The base acknowledges, and the
   acknowledgement travels back the same way, so each drone knows whether its
   news still has to be delivered (the `pending` number in the observation).

The code is in `src/swarm_env/anomalies.py` (`AnomalyTracker`), called from
`SwarmWorld.step()`.

### How it is measured

Per intruder that showed up (`scripts/evaluate.py`, second table):

| Metric | Meaning |
|---|---|
| detected | share of intruders some drone saw |
| reported | share of intruders the base heard about |
| detect delay | ticks from arrival to first sighting |
| report delay | ticks from first sighting to the base |
| tracked | share of the intruders' time on the map that some drone had them in view |
| handoffs | times per episode a tracker passed an intruder to another drone |

### Turning it off

`SwarmConfig(anomalies=None)` (or `--no-anomalies` in the scripts) removes the
walkers and the base station, and the observation goes back to 288 numbers.
Models trained before anomalies existed load this way automatically.

## 10. How the drones learn

### One brain, many drones

All drones share one neural network (the policy). Each drone feeds it its own
307 observation numbers and gets back its own 3 action numbers. They behave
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

* **actor** (the policy): 307 inputs, two hidden layers of 64 neurons, 3
  outputs. The outputs are the centre of a bell curve for each velocity; during
  training the actual action is sampled around that centre, which is how the
  drone tries new things.
* **critic**: same shape but 1 output, its guess of how much reward is still to
  come from the current situation. It is only used during training, to judge
  whether an action turned out better or worse than expected.

About 48,000 numbers (weights) in total.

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

## 11. Baselines

Classical algorithms ported from the Elixir simulator, used to compare against
the trained policy. All of them fly at the best camera altitude.

| Name | Behaviour |
|---|---|
| `static` | never moves |
| `hover` | stays in place, only climbs to altitude 120 |
| `random_walk` | random step every tick |
| `aim_random_walk` | flies to a random point, then picks another |
| `heatmap_walk` | flies to the stalest cell it knows about nearby |
| `heatmap_respond` | `heatmap_walk`, but the drone closest to a known intruder flies over it and follows it (not in Elixir) |

None of the Elixir algorithms knows about intruders; they only find them by
passing over them. `heatmap_respond` is a hand-written reference for the
response part, so the trained policy has something to beat there too.

PSO, ACO and GWO exist in the Elixir simulator but are not ported yet.

## 12. Results so far

### Patrol

Map `city`, 4 drones, 800 ticks, 3 episodes with the same seeds, anomalies off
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

### Anomalies

Baselines, with the handoff rule. Map `city`, 4 drones, 800 ticks, 10
episodes, 3 intruders per episode:

| Policy | Detected | Reported | Detect delay | Report delay | Tracked | Handoffs | Reward |
|---|---|---|---|---|---|---|---|
| hover | 33% | 33% | 134 | 0 | 17% | 2.1 | -388 |
| random_walk | 70% | 70% | 124 | 0 | 28% | 3.4 | 371 |
| aim_random_walk | 100% | 100% | 47 | 22 | 53% | 8.3 | 844 |
| heatmap_walk | 97% | 93% | 92 | 58 | 28% | 4.2 | 880 |
| heatmap_respond | 93% | 93% | 73 | 85 | 68% | 4.9 | 1249 |

Following intruders (`heatmap_respond`) doubles the tracked time, and the
reward agrees. It also shows the cost of answering: the drone that follows an
intruder drifts away from the others, so its report reaches the base later. A
test pins this order (`test_responding_pays_more_than_only_patrolling`).
`aim_random_walk` finds intruders sooner because it roams the whole map, at the
price of flying through everyone's zone.

**First trained model** (`runs/anomalies_city`, 600k steps, trained before the
handoff rule existed, so it is evaluated without it). It detects every
intruder and finds them fastest (30 ticks), reports all of them, and keeps the
patrol quality of the patrol-only model (4% intrusion). But it does not chase:
it keeps intruders in view 35% of the time against 20% for the patrol-only
model flown blind to them, and when an intruder is far away and the drone is
the one in charge, it moves toward it no more often than the blind model does.
It found the intruders by patrolling well, not by going after them.

**Second trained model** (`runs/anomalies_handoff`, 1.5M steps, 5 intruders,
tracking weight 2.5, trained with an earlier handoff rule based on zones and
evaluated here with the current one). Map `city`, 4 drones, 800 ticks, 10
episodes, 5 intruders:

| Policy | Detected | Reported | Detect delay | Report delay | Tracked | Handoffs |
|---|---|---|---|---|---|---|
| heatmap_walk | 94% | 92% | 51 | 57 | 40% | 7.9 |
| heatmap_respond | 100% | 96% | 50 | 80 | 77% | 7.0 |
| PPO | 98% | 86% | 49 | 93 | 52% | 3.2 |

It keeps intruders in view more than the first model (52% against 40% for the
first model flown in the same setting) and keeps the clean zones (4% late
intrusion, the lowest idleness of all, 38). But it still does not go after an
intruder it is in charge of when that intruder is far away: it holds on to the
one it already sees. Staying over an intruder also takes it off the relay
chain, so fewer reports reach the base (86%) and later. The training curve is
flat from about 400k steps.

More detail, and the reasoning behind each design choice, in
[`docs/design.md`](docs/design.md).

## 13. Watching a simulation

```powershell
python scripts\watch.py                                          # heatmap_walk on city
python scripts\watch.py --policy aim_random_walk --map scattered_islands --n-drones 6
python scripts\watch.py --model runs\patrol_city\model.zip
python scripts\watch.py --model runs\patrol_city\model.zip --map maze_corridors   # a map it never trained on
python scripts\watch.py --model runs\patrol_city\model.zip --save out.gif         # save a GIF instead
python scripts\watch.py --policy heatmap_respond                                   # intruders being followed
```

The window has three panels:

* **Top-down map.** Each cell has the colour of the drone that owns it; black
  is unexplored and light grey is explored but unowned. Also shown: buildings
  (darker means taller), each drone's camera circle, and dotted lines between
  drones in radio range. A red outline means the drone's last move was blocked.
  `--view idleness` shows how stale each cell is instead. With anomalies on:
  the base station is a black triangle, and the dashed circle around it is how
  far a drone at altitude 120 can be and still reach it; green squares are
  authorized walkers; a red circle is an intruder nobody has seen yet; an X is
  an intruder that has been seen (orange while the base has not heard of it,
  red once it is reported). A solid line in a drone's colour joins each
  intruder to its tracker; when the line jumps to another drone, that is a
  handoff.
* **3D view.** Buildings at their real heights and drones at their real
  altitude. The dashed green line marks the camera limit (120). Drag to rotate.
* **Curves.** Explored and claimed share of the map, and mean speed, over the
  episode.

The title shows how many intruders have arrived, been detected and been
reported, and how many are in view right now. At the end of each episode the
terminal prints the same summary.

Keys: `space` pauses, `up`/`down` change the speed, `n` jumps to the next
episode. `--layout top` hides the 3D and curves and runs much faster.

## 14. From Python to Elixir

`scripts/export_onnx.py` saves the trained actor as an ONNX file, a standard
format for neural networks. The file takes 307 numbers in (288 for a model
trained without anomalies) and gives 3 numbers out, the same as in Python, and the script checks that it gives the same
answers as the original model (difference around 0.0000001).

The plan in Elixir is to load it with [Ortex](https://github.com/elixir-nx/ortex)
(`Ortex.load/1`, `Ortex.run/2`) inside a new algorithm module, so the trained
policy plugs into the simulator the same way PSO or random walk do. For that,
Elixir will also have to build the same observation, and model the walkers,
the registry and the base station. This part is not done yet.

## 15. Code map

```
src/swarm_env/
  world.py          the simulation: movement, collisions, cameras, territory, radio, reward
  anomalies.py      walkers, identifiers, report tables and the base station
  coverage.py       the cell grid, idleness, and the camera model
  observations.py   builds the numbers each drone sees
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

## 16. Configuration reference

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
| `anomalies` | `AnomalyConfig()` | walkers and reporting; `None` turns them off |

`AnomalyConfig` (`anomalies.py`):

| Field | Default | Meaning |
|---|---|---|
| `n_authorized` | 3 | walkers with a registered identifier |
| `n_intruders` | 3 | intruders per episode |
| `unknown_tag_share` | 0.5 | share of intruders with an unregistered identifier (the rest have none) |
| `walk_speed` | 1.5 | ground distance per tick |
| `intruder_lifetime` | (150, 350) | ticks an intruder stays |
| `arrival_window` | 0.75 | intruders arrive during this share of the episode |
| `base_range` | None | radio range of the base; None uses `comm_radius` |
| `memory` | 100 | ticks after which a drone forgets an anomaly it has no news about |
| `handoff` | True | one tracker per intruder, handed to a drone that comes close enough to see it too; False shares the tracking reward between everyone watching |
| `release_after` | 60 | ticks without sight before a tracker lets its intruder go |
| `handoff_cooldown` | 10 | ticks a drone keeps an intruder it just took before it can hand it on |
| `handback_after` | 60 | ticks before a drone can take back an intruder it handed over |

Most of these are also flags of `train_ppo.py` (run it with `--help`).

## 17. Tests

```powershell
python -m pytest
```

About 220 tests, in `tests/`. Besides the usual checks, some of them protect
the important properties:

* the maps match the Elixir files (`test_maps.py`);
* with infinite walls, collisions follow the Elixir rule exactly (`test_geometry.py`);
* drones never overlap, even in a crowd (`test_world.py`);
* news travels one hop per tick over the radio (`test_world.py`);
* the reward ranks "sweep your zone" above "freeze" above "roam everywhere" (`test_world.py`);
* hiding above the roofs earns nothing (`test_world.py`);
* walkers without a registered identifier, and only those, become anomalies
  (`test_anomalies.py`);
* reports hop to the base and acknowledgements hop back, one tick per hop
  (`test_anomalies.py`);
* an intruder changes tracker when another drone comes close enough to see
  it, even if the tracker is right on top of it; drones already watching
  together keep it where it is, and the old tracker cannot take it straight
  back (`test_anomalies.py`);
* following intruders pays more than ignoring them (`test_anomalies.py`).

## 18. Troubleshooting

| Problem | Cause and fix |
|---|---|
| `ModuleNotFoundError: No module named 'swarm_env'` | You are using the system Python instead of the venv. Activate it, or run `.\.venv\Scripts\python ...`. |
| `.venv\Scripts\activate: The module '.venv' could not be loaded` | That is PowerShell. Use `.\.venv\Scripts\Activate.ps1`, from inside `tesis-rl-env`. |
| `expects 288 observation values but this scenario produces 307` | The model was trained without anomalies and the scenario has them. `watch.py` and `evaluate.py` handle this on their own when the model has its `config.json`; otherwise add `--no-anomalies`. |
| `expects 286 observation values but this scenario produces 288` | The model was trained with an older version of the observation. Train a new one. |
| `OMP: Error #15` | Two copies of OpenMP (numpy and torch) on Windows/Anaconda. The package already works around it; if you write your own script, `import swarm_env` before `numpy`. |
| Training stops halfway | If it was started from a tool that stops background jobs when memory runs low, run it from your own terminal and close heavy programs. |

## 19. Limitations and next steps

* The trained models find intruders and hold on to the ones they see, but do
  not go after far ones; `heatmap_respond` still keeps intruders in view
  longer.
* Two drones that see the same intruder can be up to 240 apart, but the radio
  reaches 150. The handoff is treated as one direct message between them, even
  beyond radio range.
* Drones fly at full speed all the time; a speed cost is the next thing to try.
* A drone reads a walker's identifier as soon as the walker is in its camera
  circle, from any altitude in the camera band. A real tag reader would need
  to be closer.
* Walkers wander at random. They do not react to the drones, and intruders do
  not head for anything in particular.
* PSO, ACO and GWO are not ported to Python yet.
* The trained model does not run inside Elixir yet.
* Walls collide with a drone's centre, not its whole sphere.
* Drones know the building layout in advance, like the Elixir algorithms.
* No real flight physics: a drone is a moving sphere, not an aircraft.
* The reward weights were chosen by reasoning and scripted checks, not by a
  systematic search.
