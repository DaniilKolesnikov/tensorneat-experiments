# TensorNEAT Evolution Experiments

Real-time continuous evolution simulation using [TensorNEAT](https://github.com/EMI-Group/tensorneat) (JAX-based NEAT). Creatures live, die, and reproduce without discrete generations — energy runs out, they starve; two compatible creatures accumulate enough energy and mate, producing offspring via NEAT crossover + mutation.

## How it works

Each creature is a small neural network (13 inputs → 6 outputs) that controls movement and signals readiness to mate. Heritable traits (aggression, speed multiplier, body size) are encoded directly in the genome as extra output nodes, read once at birth.

**Inputs (13):** nearest food ×3, 2nd nearest food ×2, nearest creature ×5, self (energy, cos θ, sin θ)

**Outputs (6):**
| # | Meaning | Applied |
|---|---------|---------|
| 0 | speed (tanh) | every step |
| 1 | angular velocity (tanh) | every step |
| 2 | mate signal (sigmoid) | every step |
| 3 | aggression trait (sigmoid) | read once at birth |
| 4 | speed multiplier trait | read once at birth |
| 5 | body size trait | read once at birth |

**Evolution loop (no generations):**
- Energy decays every step (faster for larger creatures)
- Eating food or killing prey restores energy
- Two creatures of the same NEAT species that are nearby, have enough energy, and both output a high mate signal → NEAT crossover + mutation → offspring
- Creatures die from starvation or old age (lifespan scales with size × aggression)

## Files

| File | Purpose |
|------|---------|
| `realtime_evo.py` | `World` simulation class + `SpeciesTracker` |
| `viz.py` | `PygameRenderer` + `TerminalStats` (no simulation imports) |
| `run_evo.py` | CLI entry point |
| `creature_sim.py` | Earlier generational simulation (reference) |

## Running

```bash
# Install dependencies
uv sync

# Visual mode (requires a display)
uv run python run_evo.py

# Headless (terminal stats only)
uv run python run_evo.py --headless

# Options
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

First run compiles JAX functions (~5 s), then runs in real time.

## What you'll see

The initial random-brained population (~150) shrinks to ~40 as poor navigators starve. Over thousands of steps the birth rate climbs as descendants evolve better food-finding, mating behaviour, and trait combinations. Predator-leaning creatures (aggression > 0.6) will hunt and kill smaller/weaker individuals.

```
[step         200]  alive=  122  species=  1  births=     39  deaths=     67  fps=38.0
[step       4,800]  alive=   59  species=  1  births=    266  deaths=    357  fps=31.5
[step       6,000]  alive=   90  species=  1  births=    390  deaths=    450  fps=25.5
```

## Configuration

All parameters live in the `Configuration` dataclass at the top of `realtime_evo.py`:

```python
@dataclass
class Configuration:
    N_FOOD            = 600    # food pellets in the world
    BASE_ENERGY_DECAY = 0.12   # energy lost per step (× size^1.5)
    MATE_PROXIMITY    = 25.0   # mating range (world units)
    SPECIES_THRESHOLD = 3.0    # NEAT compatibility distance cutoff
    # … and more
```

## Performance

Tested on CPU (JAX without GPU):

| Creatures alive | Steps/s | Notes |
|----------------|---------|-------|
| ~150 | ~90 | warm-up done |
| ~40–60 | ~100–110 | after initial die-off |

Batch NN inference (600 genomes/step) and crossover+mutation are JIT-compiled. Birth events add ~30 ms each; normal steps run in ~8–10 ms.
