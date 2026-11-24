# swarm_policy

Runs the policy trained in Python inside Elixir, through
[Ortex](https://github.com/elixir-nx/ortex) (ONNX Runtime bindings).

- `SwarmPolicy`: load an exported `.onnx`, get actions for one drone or a batch.
- `SwarmPolicy.Algorithm`: the policy with the callbacks of `Simulator.Algorithm`
  from the Elixir Swarm Simulator (`compute_step/1`, `format_state/1`).
- `test/parity_test.exs`: the actions must match Stable-Baselines3 on real
  observations recorded in Python.
- `bench/latency.exs`: time per decision.

Ortex compiles its native part from Rust, so `cargo` must be installed.

## Regenerate the data and run

From `tesis-rl-env/`:

```bash
.venv/Scripts/python scripts/export_parity_set.py \
    --model runs/anomalies_keep/checkpoints/ppo_1400000_steps.zip \
    --output elixir/swarm_policy/priv/p4
```

From this folder:

```bash
mix deps.get
mix test                   # parity with SB3
mix run bench/latency.exs  # time per decision
```

Results on the development PC (P4, seed 0, 1.4M steps; 9600 observations from
3 episodes on city):

| Check | Result |
|---|---|
| max abs error vs SB3 | 1.0e-6 |
| one drone per call | ~50 us |
| 4 drones per call | ~12 us per drone |

## What is missing

The observation (307 values) is still built in Python. The Elixir simulator
is 2D and has no altitude, roofs, camera band or intruders, and its radio range
is 50 instead of 150, so building the same observation there means porting
those parts of the environment first.
