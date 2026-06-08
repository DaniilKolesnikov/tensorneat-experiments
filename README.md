# TensorNEAT Real-Time Evolution Simulation

Real-time continuous evolution simulation using [TensorNEAT](https://github.com/EMI-Group/tensorneat) (JAX-based NEAT). Creatures live, die, and reproduce without discrete generations — energy runs out, they starve; two compatible creatures with enough energy and proximity mate, producing offspring via NEAT crossover and mutation.

---

## Table of Contents

1. [How It Works](#how-it-works)
2. [Neural Network Design](#neural-network-design)
3. [Heritable Traits](#heritable-traits)
4. [Mating and Reproduction](#mating-and-reproduction)
5. [Speciation](#speciation)
6. [Step Loop Internals](#step-loop-internals)
7. [Performance Architecture](#performance-architecture)
8. [Configuration Reference](#configuration-reference)
9. [Files](#files)
10. [Running](#running)
11. [Expected Dynamics](#expected-dynamics)
12. [Tuning Guide](#tuning-guide)

---

## How It Works

Standard NEAT runs in discrete generations: evaluate all genomes, rank them by fitness, breed the next generation. This simulation discards that structure entirely.

Instead, each creature exists as a persistent slot in a fixed-size array (`N_MAX = 600`). Every simulation step:

- Each creature's neural network reads sensory data and outputs movement commands plus a mate-readiness signal.
- Energy drains continuously; food eating and predation replenish it.
- Creatures die when energy hits zero or when they reach their maximum age.
- Two creatures of the same NEAT species that are close enough, both willing (high mate signal), and both well-fed spontaneously produce an offspring via NEAT crossover and mutation.

There is no fitness function. Selection pressure is purely ecological: creatures that navigate to food survive longer and reproduce more. Traits like aggression, speed, and body size co-evolve with the network topology because they are encoded directly as extra output nodes — their values are part of the genome and change through mutation and crossover just like connection weights.

---

## Neural Network Design

Each creature runs a NEAT network: `13 inputs → variable hidden topology → 6 outputs`.

The genome is a `DefaultGenome` from TensorNEAT with:

```
max_nodes = 30   (node slots; NaN-padded for empty)
max_conns = 150  (conn slots; initial topology uses 78 = 13×6)
output_transform = None   (activations applied manually per output)
node activations: tanh, sigmoid, relu, identity
aggregation: sum
```

### Inputs (13)

| Index | Meaning | Range |
|-------|---------|-------|
| 0 | Nearest food: dx / WORLD_W | [-1, 1] |
| 1 | Nearest food: dy / WORLD_H | [-1, 1] |
| 2 | Nearest food: distance / diagonal | [0, 1] |
| 3 | 2nd nearest food: dx / WORLD_W | [-1, 1] |
| 4 | 2nd nearest food: dy / WORLD_H | [-1, 1] |
| 5 | Nearest creature: dx / WORLD_W | [-1, 1] |
| 6 | Nearest creature: dy / WORLD_H | [-1, 1] |
| 7 | Nearest creature: distance / diagonal | [0, 1] |
| 8 | Nearest creature: energy / MAX_ENERGY | [0, 1] |
| 9 | Nearest creature: aggression trait | [0, 1] |
| 10 | Self: energy / MAX_ENERGY | [0, 1] |
| 11 | Self: cos(heading angle) | [-1, 1] |
| 12 | Self: sin(heading angle) | [-1, 1] |

Directions use toroidal (wrap-around) distances: `dx -= WORLD_W * round(dx / WORLD_W)`. All inputs are computed in vectorized NumPy via broadcast pairwise distance matrices — no Python loops over creatures.

### Outputs (6)

| Index | Meaning | Activation | When used |
|-------|---------|------------|-----------|
| 0 | Speed fraction | tanh → [-1, 1] | Every step × MAX_SPEED × speed_mul trait |
| 1 | Angular velocity | tanh → [-1, 1] | Every step × MAX_ROT |
| 2 | Mate signal | sigmoid → [0, 1] | Every step — triggers mating check |
| 3 | Aggression trait | sigmoid → [0, 1] | Once at birth (zero-input pass) |
| 4 | Speed multiplier trait | sigmoid → [0.5, 1.5] | Once at birth |
| 5 | Body size trait | sigmoid → [0.5, 2.0] | Once at birth |

`output_transform=None` means `DefaultGenome` does not apply activation to outputs automatically. `tanh` and `sigmoid` are applied manually in `step()` on the raw output array.

---

## Heritable Traits

Outputs 3–5 encode heritable traits. They are **not used for movement** — they are read exactly once when a creature is born via a **zero-input forward pass**:

```python
raw = genome.forward(state, genome.transform(state, nodes, conns), zeros(13))
aggression = sigmoid(raw[3])               # [0, 1]
speed_mul  = 0.5 + sigmoid(raw[4])         # [0.5, 1.5]
size       = 0.5 + 1.5 * sigmoid(raw[5])   # [0.5, 2.0]
```

Because these outputs are part of the genome, they evolve naturally: mutation can shift connection weights into output node 3 (aggression) and crossover inherits the topology that shaped that output from either parent. No special trait-evolution mechanism is needed.

**Trait effects:**

| Trait | Effect |
|-------|--------|
| `aggression` | Controls predation. Creatures with aggression > 0.6 can kill nearby creatures with lower aggression. High aggression × high size → shorter lifespan (`max_age = BASE_MAX_AGE / (1 + aggression × size)`). |
| `speed_mul` | Scales movement speed. `effective_speed = tanh(output[0]) × MAX_SPEED × speed_mul`. Higher speed means faster navigation but indirectly higher energy cost through more frequent movement. |
| `size` | Scales energy decay (`BASE_ENERGY_DECAY × size^1.5`), eating radius (`EAT_RADIUS × size`), and predation radius (`PREDATION_RADIUS × size`). Larger creatures eat more food per step but pay higher metabolic cost. |

Lifespan (`max_age`) is derived from traits: `int(BASE_MAX_AGE / max(0.5, 1 + aggression × size))`, floored at `MIN_MAX_AGE = 500` steps.

---

## Mating and Reproduction

### Trigger Conditions

A creature is a **mating candidate** if all of the following hold on the current step:

1. `alive == True`
2. `mate_signal > MATE_SIGNAL_THRESHOLD` (0.6) — output 2 after sigmoid
3. `energy > MATE_ENERGY_THRESHOLD` (35.0)
4. `mating_cooldown == 0`

Valid **pairs** additionally require:

5. Same `species_id`
6. Distance < `MATE_PROXIMITY` (25.0, toroidal)

### Crossover + Mutation

When a valid pair is found:

1. Both parents lose `MATING_COST = 25` energy. If either drops to ≤ 0, they die immediately (reproduction still proceeds).
2. The higher-energy parent becomes the NEAT **winner** — required by `DefaultCrossover`, which inherits matching genes from the winner and disjoint genes from the winner only.
3. `execute_crossover(winner, loser)` produces a child genome.
4. `execute_mutation(child)` applies stochastic structural and weight mutations:
   - `conn_add = 0.30`, `conn_delete = 0.15` (connection rates)
   - `node_add = 0.10`, `node_delete = 0.05` (node rates)
5. Traits and `max_age` are read from the child genome via zero-input forward pass.
6. Child is placed at a random offset (±5 world units) from the winner parent.
7. All three (parent A, parent B, child) receive `MATE_COOLDOWN = 150` step cooldown.

Both crossover and mutation are wrapped in a single `@jax.jit` function (`_jit_reproduce`) to avoid XLA recompilation on every birth event.

### Population Capacity

There is no hard population cap, but reproduction requires a free slot (`alive == False`). With `N_MAX = 600` slots, the population is naturally bounded by available space. Resource scarcity (food) is the primary regulator at lower populations.

---

## Speciation

`SpeciesTracker` maintains a dictionary of **species centers** (representative genomes). When a new creature is born, it is compared against every center using `execute_distance` (NEAT compatibility distance):

```
distance = disjoint_coeff × |disjoint genes| + weight_coeff × mean(|weight diffs|)
         = 1.0 × disjoint + 0.4 × weight_diff
```

If the minimum distance to any center is below `SPECIES_THRESHOLD = 3.0`, the creature joins that species. Otherwise a new species is created with the creature as its center.

The initial population all shares one species (all genomes start from the same `genome.initialize` topology). Speciation occurs as topologies diverge over thousands of steps — adding or deleting nodes and connections changes the disjoint gene count significantly.

Empty species (no living members) are pruned every `SPECIES_PRUNE_INTERVAL = 1000` steps.

**Mating is same-species only.** This prevents incompatible topologies from crossing (which would produce broken networks) and naturally clusters evolution into ecological niches.

---

## Step Loop Internals

`World.step()` runs 10 subsystems in order:

```
1. Sensory inputs     — vectorized broadcast pairwise distances (food + creatures)
2. Batch NN inference — JIT vmap over all 600 genome slots
3. Movement           — angle update, position wrap (toroidal)
4. Energy decay       — BASE_ENERGY_DECAY × size^1.5 per alive creature
5. Aging deaths       — kill creatures where age >= max_age
6. Food eating        — (A×F) distance matrix; first eater within radius gets pellet
7. Predation          — predators kill nearest valid prey within radius
8. Starvation deaths  — kill creatures where energy <= 0
9. Food respawn       — all eaten pellets respawn at random positions
10. Mating            — find valid pairs, run crossover+mutation for each
    [every 1000 steps] prune empty species
```

**Food eating detail:** An `(A, F)` distance matrix is computed once per step. Only food indices where `can_eat.any(axis=0)` is True are looped — typically a small fraction of `N_FOOD`. This avoids the O(A × F) Python loop.

**Predation detail:** Only creatures with `aggression > PREDATOR_THRESHOLD = 0.6` participate as predators. A predator kills the first creature within `PREDATION_RADIUS × size` that has strictly lower aggression than the predator. Predation gains `PREDATION_ENERGY = 25` for the killer.

**Dead slot safety:** Killed creatures have their genome slot reset to `base_nodes / base_conns` (the initial topology from `genome.initialize`). This ensures JAX's `vmap` in `_batch_infer` never receives an all-NaN genome — it infers the base network instead, whose outputs are discarded since `alive[slot] == False`.

---

## Performance Architecture

### The JAX / NumPy split

TensorNEAT operates on JAX arrays, which are immutable and trigger XLA recompilation if shapes change. The simulation needs mutable population arrays (creatures die and are born constantly). The solution:

- **Population stored as NumPy** arrays `(N_MAX, ...)` — mutable, indexed freely.
- **Converted to JAX only at inference time**: `jnp.array(all_nodes_np)` before `_batch_infer`.
- **Mutations write back to NumPy**: `all_nodes_np[slot] = np.array(child_nodes)`.

This avoids JAX's immutability constraint without sacrificing inference throughput.

### JIT-compiled functions

Four functions are JIT-compiled at startup:

| Function | Input shapes | Purpose |
|----------|-------------|---------|
| `_batch_infer` | `(600,30,5), (600,150,3), (600,13)` | vmap inference over all 600 slots |
| `_jit_reproduce` | `(30,5), (150,3) × 2, key, scalar, (3,)` | crossover + mutation in one pass |
| `_jit_trait_infer` | `(30,5), (150,3)` | zero-input forward for birth traits |
| `_jit_distance` | `(30,5), (150,3) × 2` | NEAT compatibility distance |

All shapes are **static** — dead slots hold the base genome so the arrays are always `(600, 30, 5)` / `(600, 150, 3)`. XLA compiles once and reuses the compiled kernel for every subsequent call.

### Warm-up

`world.warm_up()` pre-compiles all four functions before the main loop by calling each with a dummy input and calling `.block_until_ready()`. This takes ~5 seconds on first run and prevents compilation spikes mid-simulation.

Without warm-up, the first mutation call triggers a ~2-second XLA compilation that freezes the simulation.

### Typical performance (CPU, JAX without GPU)

| Creatures alive | Steps/s | Step time |
|----------------|---------|-----------|
| ~150 (initial) | ~90 | ~11 ms |
| ~40–60 (after die-off) | ~100–110 | ~9 ms |
| Birth step | — | ~30 ms |

`_batch_infer` always runs on all 600 slots; cost is approximately constant regardless of alive count. The variable cost comes from mating events (30 ms each) and sensory input computation (scales with alive count).

---

## Configuration Reference

All constants are defined at module level in `realtime_evo.py`:

### World

| Constant | Default | Effect |
|----------|---------|--------|
| `WORLD_W`, `WORLD_H` | 800.0 | World dimensions (toroidal) |
| `N_MAX` | 600 | Maximum creature slots (hard buffer size) |
| `N_FOOD` | 200 | Food pellets in world (constant — eaten pellets respawn immediately) |

### Neural network

| Constant | Default | Notes |
|----------|---------|-------|
| `N_INPUTS` | 13 | Fixed; changing requires re-defining input computation |
| `N_OUTPUTS` | 6 | Fixed; outputs 3–5 are trait outputs |
| `MAX_NODES` | 30 | Max nodes per genome (includes inputs + outputs) |
| `MAX_CONNS` | 150 | Max connections per genome; initial topology uses 78 |

### Energy

| Constant | Default | Effect |
|----------|---------|--------|
| `INIT_ENERGY` | 80.0 | Energy each newborn creature starts with |
| `MAX_ENERGY` | 120.0 | Energy cap (eating/killing cannot exceed this) |
| `FOOD_ENERGY` | 20.0 | Energy gained per food pellet eaten |
| `BASE_ENERGY_DECAY` | 0.12 | Energy lost per step, multiplied by `size^1.5`. Increase to speed up evolution pressure; decrease to help random-brain creatures survive longer. |
| `PREDATION_ENERGY` | 25.0 | Energy gained by killing prey |
| `MATING_COST` | 25.0 | Energy lost per parent on reproduction |

### Movement

| Constant | Default | Effect |
|----------|---------|--------|
| `MAX_SPEED` | 3.0 | World units/step at full speed output. Scales with `speed_mul` trait. |
| `MAX_ROT` | 0.35 | Max turn per step in radians (~20°). |
| `EAT_RADIUS` | 3.5 | Food eating range, multiplied by `size` trait. Increase to help random-brain creatures survive. |

### Mating

| Constant | Default | Effect |
|----------|---------|--------|
| `MATE_SIGNAL_THRESHOLD` | 0.6 | Minimum mate signal (output 2) to be a candidate. Lower = more frequent mating. |
| `MATE_ENERGY_THRESHOLD` | 35.0 | Minimum energy to be a mating candidate. |
| `MATE_PROXIMITY` | 25.0 | Maximum mating distance in world units. |
| `MATE_COOLDOWN` | 150 | Steps a creature cannot mate after reproducing. |

### Predation

| Constant | Default | Effect |
|----------|---------|--------|
| `PREDATOR_THRESHOLD` | 0.6 | Aggression trait above which a creature becomes a predator. |
| `PREDATION_RADIUS` | 5.0 | Kill range, multiplied by `size` trait. |

### Aging

| Constant | Default | Effect |
|----------|---------|--------|
| `BASE_MAX_AGE` | 8000 | Max lifespan in steps for a creature with `aggression=0, size=0.5`. |
| `MIN_MAX_AGE` | 500 | Minimum lifespan regardless of traits. Prevents extreme aggression+size combos from dying immediately. |

### Speciation

| Constant | Default | Effect |
|----------|---------|--------|
| `SPECIES_THRESHOLD` | 3.0 | NEAT compatibility distance cutoff. Lower = more species (finer partitioning). Higher = fewer species (coarser). |
| `SPECIES_PRUNE_INTERVAL` | 1000 | Steps between empty-species cleanup. |

---

## Files

| File | Purpose |
|------|---------|
| `realtime_evo.py` | `World` + `SpeciesTracker` — all simulation logic, no rendering |
| `viz.py` | `PygameRenderer` + `TerminalStats` — visualization only, no simulation imports |
| `run_evo.py` | CLI entry point; connects `World` and renderers |
| `creature_sim.py` | Earlier generational simulation using `Pipeline` (reference only) |
| `tensorneat/` | TensorNEAT source (editable install) |

`viz.py` is fully isolated — it receives a plain `dict` from `world.get_render_data()` and knows nothing about `World` or TensorNEAT. This means it can be replaced or mocked without touching simulation code.

---

## Running

```bash
# Install dependencies (creates .venv automatically)
uv sync

# Visual mode (requires a display)
uv run python run_evo.py

# Headless — terminal stats only, no pygame
uv run python run_evo.py --headless

# All options
uv run python run_evo.py --help
```

```
options:
  --seed INT             Random seed (default: 42)
  --init-pop INT         Initial population size (default: 150)
  --headless             Disable pygame visualization
  --steps-per-frame INT  Simulation steps per render frame (default: 3)
  --target-fps FLOAT     Target render FPS (default: 30)
  --log-interval INT     Terminal print interval in steps (default: 200)
```

**First run:** JAX compiles all 4 JIT functions on startup (~5 s). Subsequent runs with the same shapes skip recompilation (XLA cache).

**Visual output:** Creatures are colored circles (color = species, brightness = energy). A short line segment indicates heading direction. Red-tinted circles are predators (aggression > 0.6). Green dots are food pellets. The right sidebar shows live stats.

---

## Expected Dynamics

```
[step       200]  alive=  122  species=  1  births=     39  deaths=     67  fps=38.0
[step     1,200]  alive=   45  species=  1  births=     99  deaths=    204  fps=38.9
[step     4,800]  alive=   59  species=  1  births=    266  deaths=    357  fps=31.5
[step     6,000]  alive=   90  species=  1  births=    390  deaths=    450  fps=25.5
[step    10,200]  alive=   55  species=  1  births=    769  deaths=    864  fps=30.4
```

**Phase 1 (steps 0–1000):** The initial population of random-brained creatures mostly fails to navigate to food. Population drops from ~150 to ~40. Birth rate is low because most creatures lack the energy for mating.

**Phase 2 (steps 1000–5000):** Survivors and their descendants begin finding food more reliably. Birth rate climbs; death rate remains high but births keep up. Population stabilizes in the 40–70 range.

**Phase 3 (steps 5000+):** Fitter lineages dominate. Birth rate can exceed death rate, pushing population above 80–100. Speciation may begin if topological divergence accumulates.

Predator-lineage creatures (high aggression + size) tend to appear as a distinct ecological niche: lower population, shorter lifespan, higher energy gain per step.

---

## Tuning Guide

**Population going extinct quickly:**
- Increase `N_FOOD` (more food density).
- Decrease `BASE_ENERGY_DECAY` (lower metabolic cost).
- Increase `EAT_RADIUS` (easier to eat).
- Increase `INIT_ENERGY` (more time to learn as newborns).
- Lower `MATE_SIGNAL_THRESHOLD` or `MATE_ENERGY_THRESHOLD` (easier to reproduce).

**Population explodes and fills all 600 slots:**
- Decrease `N_FOOD` or `FOOD_ENERGY`.
- Increase `BASE_ENERGY_DECAY`.
- Increase `MATING_COST`.
- Decrease `MATE_PROXIMITY` (harder to find mates).

**No speciation occurring:**
- Lower `SPECIES_THRESHOLD` (finer partitioning).
- Increase `node_add` mutation rate for faster topology divergence.
- Run longer — topological divergence is slow when populations are small.

**Too many species (fragmentation):**
- Raise `SPECIES_THRESHOLD`.
- Lower `node_add` mutation rate.

**Birth steps causing visible lag:**
- `_jit_reproduce` takes ~30 ms. With the default 3 steps/frame, one birth per batch of 3 steps is barely noticeable. Multiple simultaneous births (during a population boom) can cause frame drops — increase `--steps-per-frame` to amortize.
