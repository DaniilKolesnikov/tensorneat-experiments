#!/usr/bin/env python3
"""
2D Creature Evolution using TensorNEAT
Creatures evolve neural networks to navigate a world, eat food, and survive.
Fitness = survival fraction + food eaten bonus.
"""

import sys
import jax
import jax.numpy as jnp
import numpy as np
import matplotlib
for _backend in ["TkAgg", "Qt5Agg", "GTK3Agg", "WebAgg"]:
    try:
        matplotlib.use(_backend)
        import matplotlib.pyplot as _plt_test  # noqa: F401
        break
    except Exception:
        pass
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyArrow, Circle
from matplotlib.collections import LineCollection

from tensorneat.pipeline import Pipeline
from tensorneat import algorithm, genome
from tensorneat.problem.base import BaseProblem
from tensorneat.common import State, ACT, AGG

# ═══════════════════════════════════════════════════════════════════════════
# World constants
# ═══════════════════════════════════════════════════════════════════════════
WORLD_SIZE   = 100.0
N_FOOD       = 8           # scarce food → must actively seek it
MAX_STEPS    = 600         # steps per evaluation episode
INIT_ENERGY  = 40.0
MAX_ENERGY   = 100.0
FOOD_ENERGY  = 20.0        # energy gained per food pellet
ENERGY_DECAY = 0.30        # energy lost per step  (random agent dies ~step 130)
EAT_RADIUS   = 1.5         # small — creature must aim accurately
MAX_SPEED    = 2.5         # world units per step
MAX_ROT      = 0.3         # max rotation per step (radians)

# Network I/O:
#   inputs  – nearest food (dx, dy, dist), 2nd food (dx, dy), energy, cos(θ), sin(θ)
#   outputs – speed [-1,1], angular_velocity [-1,1]   (ACT.tanh applied by genome)
N_INPUTS  = 8
N_OUTPUTS = 2


# ═══════════════════════════════════════════════════════════════════════════
# Problem
# ═══════════════════════════════════════════════════════════════════════════

class CreatureWorld(BaseProblem):
    """
    Each individual is evaluated independently in its own JAX world instance.
    Uses jax.lax.scan for a fixed-length episode (dead creatures freeze in place).
    """
    jitable = True

    def setup(self, state=State()):
        return state

    @property
    def input_shape(self):
        return (N_INPUTS,)

    @property
    def output_shape(self):
        return (N_OUTPUTS,)

    def evaluate(self, state, randkey, act_func, params):
        k1, k2, k3 = jax.random.split(randkey, 3)
        init_pos   = jax.random.uniform(k1, (2,),        maxval=WORLD_SIZE)
        init_angle = jax.random.uniform(k2, ())          * 2.0 * jnp.pi
        init_food  = jax.random.uniform(k3, (N_FOOD, 2), maxval=WORLD_SIZE)

        def step(carry, t):
            pos, angle, energy, food_pos, food_eaten, time_alive = carry
            alive = energy > 0.0

            # ── sense nearest 2 food items (toroidal wrap) ──
            raw   = food_pos - pos[None, :]
            delta = raw - WORLD_SIZE * jnp.round(raw / WORLD_SIZE)
            dists = jnp.linalg.norm(delta, axis=-1)
            idx   = jnp.argsort(dists)
            d1    = delta[idx[0]]
            d2    = delta[idx[1]]

            inputs = jnp.stack([
                d1[0] / WORLD_SIZE,
                d1[1] / WORLD_SIZE,
                dists[idx[0]] / (WORLD_SIZE * 0.5),
                d2[0] / WORLD_SIZE,
                d2[1] / WORLD_SIZE,
                energy / MAX_ENERGY,
                jnp.cos(angle),
                jnp.sin(angle),
            ])

            # ── neural decision (genome applies ACT.tanh → output ∈ [-1, 1]) ──
            out   = act_func(state, params, inputs)
            speed = out[0] * MAX_SPEED
            omega = out[1] * MAX_ROT

            # ── move ──
            new_angle = angle + omega
            new_pos   = (pos + jnp.array([jnp.cos(new_angle), jnp.sin(new_angle)]) * speed) % WORLD_SIZE

            # ── eat ──
            er   = food_pos - new_pos[None, :]
            ed   = er - WORLD_SIZE * jnp.round(er / WORLD_SIZE)
            ate  = jnp.linalg.norm(ed, axis=-1) < EAT_RADIUS
            gained        = jnp.sum(ate) * FOOD_ENERGY
            new_energy    = jnp.clip(energy - ENERGY_DECAY + gained, 0.0, MAX_ENERGY)
            new_food_eaten = food_eaten + jnp.sum(ate).astype(jnp.float32)

            # ── respawn eaten food at random positions ──
            rk         = jax.random.fold_in(randkey, t)
            respawn    = jax.random.uniform(rk, (N_FOOD, 2), maxval=WORLD_SIZE)
            new_food   = jnp.where(ate[:, None], respawn, food_pos)

            # ── freeze state after death (mask updates) ──
            out_pos    = jnp.where(alive, new_pos,         pos)
            out_angle  = jnp.where(alive, new_angle,       angle)
            out_energy = jnp.where(alive, new_energy,      energy)
            out_food   = jnp.where(alive, new_food,        food_pos)
            out_fe     = jnp.where(alive, new_food_eaten,  food_eaten)
            out_ta     = time_alive + alive.astype(jnp.float32)

            return (out_pos, out_angle, out_energy, out_food, out_fe, out_ta), None

        init = (init_pos, init_angle, INIT_ENERGY, init_food, 0.0, 0.0)
        (_, _, _, _, food_eaten, time_alive), _ = jax.lax.scan(
            step, init, jnp.arange(MAX_STEPS)
        )

        # Fitness: survival fraction (0-1) + food bonus (2 pts each)
        return time_alive / MAX_STEPS + food_eaten * 2.0

    def show(self, state, randkey, act_func, params, *args, **kwargs):
        print("Recording best creature episode…")
        traj = record_episode(state, randkey, act_func, params)
        steps_lived = len(traj["pos"])
        food_eaten  = traj["food_eaten"][-1] if steps_lived > 0 else 0
        print(f"  Lived: {steps_lived} / {MAX_STEPS} steps  |  Food eaten: {food_eaten}")
        animate_episode(traj)


# ═══════════════════════════════════════════════════════════════════════════
# Numpy episode recorder  (for visualization — runs outside JAX scan)
# ═══════════════════════════════════════════════════════════════════════════

def record_episode(state, randkey, act_func, params):
    """
    Re-run the best genome step-by-step in numpy and record the full trajectory.
    Uses same world logic as CreatureWorld.evaluate (minus early-stop masking).
    """
    seed = int(jax.device_get(randkey[0])) % (2 ** 31)
    rng  = np.random.default_rng(seed)

    pos      = rng.uniform(0, WORLD_SIZE, 2).astype(np.float32)
    angle    = float(rng.uniform(0, 2 * np.pi))
    energy   = float(INIT_ENERGY)
    food_pos = rng.uniform(0, WORLD_SIZE, (N_FOOD, 2)).astype(np.float32)

    # JIT the forward pass once for speed
    @jax.jit
    def forward(inp):
        return act_func(state, params, inp)

    hist = {"pos": [], "angle": [], "energy": [], "food": [], "food_eaten": []}
    food_eaten = 0

    for _ in range(MAX_STEPS):
        if energy <= 0:
            break

        hist["pos"].append(pos.copy())
        hist["angle"].append(angle)
        hist["energy"].append(energy)
        hist["food"].append(food_pos.copy())
        hist["food_eaten"].append(food_eaten)

        # build inputs
        raw   = food_pos - pos[None, :]
        delta = raw - WORLD_SIZE * np.round(raw / WORLD_SIZE)
        dists = np.linalg.norm(delta, axis=-1)
        idx   = np.argsort(dists)
        d1, d2 = delta[idx[0]], delta[idx[1]]

        inputs = jnp.array([
            d1[0] / WORLD_SIZE, d1[1] / WORLD_SIZE,
            dists[idx[0]] / (WORLD_SIZE * 0.5),
            d2[0] / WORLD_SIZE, d2[1] / WORLD_SIZE,
            float(energy) / MAX_ENERGY,
            float(np.cos(angle)), float(np.sin(angle)),
        ])

        out   = np.array(forward(inputs))   # already in [-1,1] (ACT.tanh)
        speed = float(out[0]) * MAX_SPEED
        omega = float(out[1]) * MAX_ROT

        angle += omega
        pos    = (pos + np.array([np.cos(angle), np.sin(angle)], dtype=np.float32) * speed) % WORLD_SIZE

        er   = food_pos - pos[None, :]
        ed   = er - WORLD_SIZE * np.round(er / WORLD_SIZE)
        ate  = np.linalg.norm(ed, axis=-1) < EAT_RADIUS
        energy      = float(np.clip(energy - ENERGY_DECAY + np.sum(ate) * FOOD_ENERGY, 0, MAX_ENERGY))
        food_eaten += int(np.sum(ate))

        if np.any(ate):
            new_pos      = rng.uniform(0, WORLD_SIZE, (N_FOOD, 2)).astype(np.float32)
            food_pos     = np.where(ate[:, None], new_pos, food_pos)

    return hist


# ═══════════════════════════════════════════════════════════════════════════
# Visualization
# ═══════════════════════════════════════════════════════════════════════════

TRAIL_LEN   = 60   # steps shown in trail
FOOD_COLOR  = "#44cc44"
CREATURE_COLOR = "#4488ff"
BG_COLOR    = "#111118"
TRAIL_COLOR = "#4488ff"
ENERGY_HIGH = "#44ff88"
ENERGY_LOW  = "#ff4444"


def animate_episode(traj, save_path=None):
    steps     = len(traj["pos"])
    positions = np.array(traj["pos"])
    angles    = np.array(traj["angle"])
    energies  = np.array(traj["energy"])
    food_hist = traj["food"]
    fe_hist   = np.array(traj["food_eaten"])

    fig = plt.figure(figsize=(14, 6), facecolor=BG_COLOR)
    fig.suptitle("TensorNEAT Creature Simulation", color="white", fontsize=13, fontweight="bold")

    gs  = GridSpec(2, 2, figure=fig, left=0.04, right=0.97, top=0.92, bottom=0.08,
                   wspace=0.28, hspace=0.45, width_ratios=[1.6, 1.0])

    # ── left: world view ──
    ax_world = fig.add_subplot(gs[:, 0], facecolor=BG_COLOR)
    ax_world.set_xlim(0, WORLD_SIZE)
    ax_world.set_ylim(0, WORLD_SIZE)
    ax_world.set_aspect("equal")
    ax_world.set_title("World", color="white", fontsize=10)
    for spine in ax_world.spines.values():
        spine.set_edgecolor("#333344")
    ax_world.tick_params(colors="#555566")

    # border
    for coord in [0, WORLD_SIZE]:
        ax_world.axhline(coord, color="#333344", lw=1)
        ax_world.axvline(coord, color="#333344", lw=1)

    # food scatter
    food0     = food_hist[0]
    scat_food = ax_world.scatter(food0[:, 0], food0[:, 1],
                                  s=80, c=FOOD_COLOR, zorder=2, alpha=0.9, marker="o")

    # trail
    trail_segments = [[(0, 0), (0, 0)]]
    trail_coll = LineCollection(trail_segments, colors=TRAIL_COLOR,
                                 linewidths=1.5, alpha=0.4, zorder=3)
    ax_world.add_collection(trail_coll)

    # creature body
    creature_dot, = ax_world.plot([], [], "o", color=CREATURE_COLOR, ms=9, zorder=5)

    # direction arrow (will be redrawn)
    arrow_container = [None]

    # stats text
    stats_text = ax_world.text(1, WORLD_SIZE - 3, "", color="white",
                                fontsize=9, va="top", ha="left",
                                bbox=dict(boxstyle="round,pad=0.3",
                                          facecolor="#222230", alpha=0.8))

    # ── top-right: energy ──
    ax_energy = fig.add_subplot(gs[0, 1], facecolor=BG_COLOR)
    ax_energy.set_title("Energy", color="white", fontsize=10)
    ax_energy.set_xlim(0, steps)
    ax_energy.set_ylim(0, MAX_ENERGY)
    ax_energy.set_xlabel("Step", color="#aaaacc", fontsize=8)
    ax_energy.tick_params(colors="#555566", labelsize=7)
    for spine in ax_energy.spines.values():
        spine.set_edgecolor("#333344")
    ax_energy.axhline(MAX_ENERGY * 0.25, color="#ff4444", lw=0.7, ls="--", alpha=0.5)
    energy_line, = ax_energy.plot([], [], color=ENERGY_HIGH, lw=1.5)

    # ── bottom-right: food eaten ──
    ax_food = fig.add_subplot(gs[1, 1], facecolor=BG_COLOR)
    ax_food.set_title("Food Eaten", color="white", fontsize=10)
    ax_food.set_xlim(0, steps)
    ax_food.set_ylim(0, max(fe_hist[-1] + 2, 5))
    ax_food.set_xlabel("Step", color="#aaaacc", fontsize=8)
    ax_food.tick_params(colors="#555566", labelsize=7)
    for spine in ax_food.spines.values():
        spine.set_edgecolor("#333344")
    food_line, = ax_food.plot([], [], color=FOOD_COLOR, lw=1.5)

    # ── energy fill color helper ──
    def energy_color(e):
        t = e / MAX_ENERGY
        r = int(68 + (255 - 68) * (1 - t))
        g = int(255 * t + 68 * (1 - t))
        return f"#{r:02x}{g:02x}88"

    def update(frame):
        t   = frame
        pos = positions[t]
        ang = angles[t]
        eng = energies[t]
        food = food_hist[t]

        # food
        scat_food.set_offsets(food)

        # trail
        t0   = max(0, t - TRAIL_LEN)
        trail = positions[t0: t + 1]
        if len(trail) >= 2:
            segs = [trail[i: i + 2] for i in range(len(trail) - 1)]
            trail_coll.set_segments(segs)
            n    = len(segs)
            alphas = np.linspace(0.05, 0.5, n)
            trail_coll.set_alpha(None)
            trail_coll.set_linewidths(np.linspace(0.5, 2.0, n))

        # creature
        creature_dot.set_data([pos[0]], [pos[1]])
        ec = energy_color(eng)
        creature_dot.set_color(ec)

        # direction arrow
        if arrow_container[0] is not None:
            arrow_container[0].remove()
        dx = np.cos(ang) * 5.0
        dy = np.sin(ang) * 5.0
        arr = ax_world.annotate(
            "", xy=(pos[0] + dx, pos[1] + dy), xytext=(pos[0], pos[1]),
            arrowprops=dict(arrowstyle="->", color=ec, lw=1.8),
            zorder=6
        )
        arrow_container[0] = arr

        # stats
        stats_text.set_text(
            f"Step {t}/{steps}  |  Energy {eng:.0f}  |  Food eaten {fe_hist[t]}"
        )

        # energy chart
        energy_line.set_data(np.arange(t + 1), energies[:t + 1])
        energy_line.set_color(energy_color(eng))

        # food chart
        food_line.set_data(np.arange(t + 1), fe_hist[:t + 1])

        return [scat_food, trail_coll, creature_dot, stats_text, energy_line, food_line]

    # subsample for smooth 30fps-ish animation
    frame_step = max(1, steps // 400)
    frames     = list(range(0, steps, frame_step))

    ani = animation.FuncAnimation(
        fig, update, frames=frames,
        interval=30, blit=False, repeat=True
    )

    if save_path:
        print(f"Saving animation to {save_path}…")
        ext = save_path.rsplit(".", 1)[-1].lower()
        if ext == "gif":
            writer = animation.PillowWriter(fps=30)
        else:
            writer = animation.FFMpegWriter(fps=30, bitrate=1800)
        ani.save(save_path, writer=writer)
        print("Saved.")
    else:
        plt.show()

    return ani


# ═══════════════════════════════════════════════════════════════════════════
# Multi-generation live plot
# ═══════════════════════════════════════════════════════════════════════════

def make_live_plot():
    """Return (fig, ax, update_fn) for live training progress."""
    fig, ax = plt.subplots(figsize=(7, 4), facecolor=BG_COLOR)
    ax.set_facecolor(BG_COLOR)
    ax.set_title("Fitness over Generations", color="white", fontsize=11)
    ax.set_xlabel("Generation", color="#aaaacc")
    ax.set_ylabel("Fitness", color="#aaaacc")
    ax.tick_params(colors="#555566")
    for sp in ax.spines.values():
        sp.set_edgecolor("#333344")

    gens, maxf, meanf = [], [], []
    line_max,  = ax.plot([], [], color="#44ff88", lw=2, label="Max")
    line_mean, = ax.plot([], [], color="#4488ff", lw=1.5, ls="--", label="Mean")
    ax.legend(facecolor="#222230", labelcolor="white", fontsize=9)
    plt.tight_layout()
    plt.ion()
    plt.show()

    def push(gen, mx, mn):
        gens.append(gen)
        maxf.append(mx)
        meanf.append(mn)
        line_max.set_data(gens, maxf)
        line_mean.set_data(gens, meanf)
        ax.relim()
        ax.autoscale_view()
        fig.canvas.draw_idle()
        fig.canvas.flush_events()

    return fig, ax, push


# ═══════════════════════════════════════════════════════════════════════════
# Training
# ═══════════════════════════════════════════════════════════════════════════

def build_pipeline():
    neat_algo = algorithm.NEAT(
        genome=genome.DefaultGenome(
            num_inputs=N_INPUTS,
            num_outputs=N_OUTPUTS,
            max_nodes=20,
            max_conns=50,
            output_transform=ACT.tanh,
            node_gene=genome.DefaultNode(
                activation_options=[ACT.tanh, ACT.sigmoid, ACT.relu, ACT.identity],
                aggregation_options=[AGG.sum],
            ),
        ),
        pop_size=150,
        species_size=12,
        survival_threshold=0.15,
        max_stagnation=20,
        genome_elitism=3,
    )

    problem = CreatureWorld()

    pipeline = Pipeline(
        algorithm=neat_algo,
        problem=problem,
        generation_limit=80,
        fitness_target=20.0,   # survive most of episode + eat food actively
        seed=0,
    )
    return pipeline


def train_with_live_plot(pipeline):
    """Run training with a live fitness plot updating each generation."""
    _, _, push = make_live_plot()

    state = pipeline.setup()
    print("Compiling…")
    import time
    import warnings
    tic = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        compiled_step = jax.jit(pipeline.step).lower(state).compile()
    print(f"Done in {time.time() - tic:.1f}s\n")

    best_fitness  = float("-inf")
    best_genome   = None
    best_state    = None

    for gen in range(pipeline.generation_limit):
        t0 = time.time()
        state, prev_pop, fitnesses = compiled_step(state)
        fitnesses_np = jax.device_get(fitnesses)

        valid = fitnesses_np[~np.isinf(fitnesses_np)]
        mx   = float(np.max(valid))   if len(valid) else 0.0
        mn   = float(np.mean(valid))  if len(valid) else 0.0

        push(gen + 1, mx, mn)

        if mx > best_fitness:
            best_fitness = mx
            idx = int(np.argmax(fitnesses_np))
            # Keep as JAX arrays so transform/forward can trace them inside fori_loop
            best_genome = (prev_pop[0][idx], prev_pop[1][idx])
            best_state  = state

        print(f"Gen {gen+1:3d} | max {mx:.3f} | mean {mn:.3f} | "
              f"{time.time()-t0:.2f}s")

        if mx >= pipeline.fitness_target:
            print("Fitness target reached!")
            break

    plt.ioff()
    return best_state, best_genome, best_fitness


# ═══════════════════════════════════════════════════════════════════════════
# Entry point
# ═══════════════════════════════════════════════════════════════════════════

def main():
    import argparse
    parser = argparse.ArgumentParser(description="TensorNEAT Creature Simulation")
    parser.add_argument("--generations", type=int, default=None,
                        help="Override generation limit")
    parser.add_argument("--pop", type=int, default=None,
                        help="Override population size")
    parser.add_argument("--save", type=str, default=None,
                        help="Save animation to this file (e.g. creature.gif or creature.mp4)")
    args = parser.parse_args()

    pipeline = build_pipeline()
    if args.generations:
        pipeline.generation_limit = args.generations
    if args.pop:
        pipeline.algorithm.pop_size = args.pop
        pipeline.pop_size = args.pop

    print("=" * 60)
    print("  TensorNEAT Creature Simulation")
    print(f"  World: {WORLD_SIZE}×{WORLD_SIZE} | Food: {N_FOOD} pellets | "
          f"Steps/eval: {MAX_STEPS}")
    print(f"  Energy decay: {ENERGY_DECAY}/step | Eat radius: {EAT_RADIUS}")
    print(f"  Network: {N_INPUTS} inputs → {N_OUTPUTS} outputs")
    print(f"  Population: {pipeline.pop_size} | Generations: {pipeline.generation_limit}")
    print("=" * 60)

    best_state, best_genome, best_fitness = train_with_live_plot(pipeline)

    print(f"\nBest fitness: {best_fitness:.3f}")

    # visualize best creature
    key = jax.random.PRNGKey(42)
    transformed = pipeline.algorithm.transform(best_state, best_genome)
    act_func    = pipeline.algorithm.forward

    traj = record_episode(best_state, key, act_func, transformed)
    steps_lived = len(traj["pos"])
    food_eaten  = traj["food_eaten"][-1] if steps_lived > 0 else 0
    print(f"Best creature: {steps_lived}/{MAX_STEPS} steps lived, {food_eaten} food eaten")

    animate_episode(traj, save_path=args.save)


if __name__ == "__main__":
    main()
