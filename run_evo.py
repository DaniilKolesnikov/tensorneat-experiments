#!/usr/bin/env python3
"""Entry point for the real-time NEAT evolution simulation."""

import argparse
import time
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "tensorneat", "src"))

from realtime_evo import World, Config


def main():
    defaults = Config()

    parser = argparse.ArgumentParser(
        description="Real-time NEAT evolution simulation",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # ── Run controls ────────────────────────────────────────────────────────
    run = parser.add_argument_group("run controls")
    run.add_argument("--seed",            type=int,   default=42)
    run.add_argument("--init-pop",        type=int,   default=150)
    run.add_argument("--headless",        action="store_true",
                     help="disable pygame visualization")
    run.add_argument("--steps-per-frame", type=int,   default=3)
    run.add_argument("--target-fps",      type=float, default=30.0)
    run.add_argument("--log-interval",    type=int,   default=200,
                     help="terminal print interval in steps")

    # ── World ────────────────────────────────────────────────────────────────
    world = parser.add_argument_group("world")
    world.add_argument("--world-w",   type=float, default=defaults.WORLD_W)
    world.add_argument("--world-h",   type=float, default=defaults.WORLD_H)
    world.add_argument("--n-max",     type=int,   default=defaults.N_MAX,
                       help="creature slot buffer size (hard cap)")
    world.add_argument("--n-food",    type=int,   default=defaults.N_FOOD)

    # ── Neural network ───────────────────────────────────────────────────────
    nn = parser.add_argument_group("neural network")
    nn.add_argument("--max-nodes",    type=int,   default=defaults.MAX_NODES)
    nn.add_argument("--max-conns",    type=int,   default=defaults.MAX_CONNS)

    # ── Energy ───────────────────────────────────────────────────────────────
    energy = parser.add_argument_group("energy")
    energy.add_argument("--init-energy",      type=float, default=defaults.INIT_ENERGY)
    energy.add_argument("--max-energy",       type=float, default=defaults.MAX_ENERGY)
    energy.add_argument("--food-energy",      type=float, default=defaults.FOOD_ENERGY)
    energy.add_argument("--energy-decay",     type=float, default=defaults.BASE_ENERGY_DECAY,
                        help="base energy lost per step (× size^1.5)")
    energy.add_argument("--predation-energy", type=float, default=defaults.PREDATION_ENERGY,
                        help="energy gained per kill")
    energy.add_argument("--mating-cost",      type=float, default=defaults.MATING_COST,
                        help="energy deducted from each parent on reproduction")

    # ── Movement ─────────────────────────────────────────────────────────────
    move = parser.add_argument_group("movement")
    move.add_argument("--max-speed",  type=float, default=defaults.MAX_SPEED,
                      help="world units/step at full output (× speed_mul trait)")
    move.add_argument("--max-rot",    type=float, default=defaults.MAX_ROT,
                      help="max turn per step in radians")
    move.add_argument("--eat-radius", type=float, default=defaults.EAT_RADIUS,
                      help="food eating range (× size trait)")

    # ── Mating ───────────────────────────────────────────────────────────────
    mating = parser.add_argument_group("mating")
    mating.add_argument("--mate-signal",    type=float, default=defaults.MATE_SIGNAL_THRESHOLD,
                        help="minimum mate-signal output to be a candidate")
    mating.add_argument("--mate-energy",    type=float, default=defaults.MATE_ENERGY_THRESHOLD,
                        help="minimum energy to be a mating candidate")
    mating.add_argument("--mate-proximity", type=float, default=defaults.MATE_PROXIMITY,
                        help="maximum mating distance in world units")
    mating.add_argument("--mate-cooldown",  type=int,   default=defaults.MATE_COOLDOWN,
                        help="steps before a creature can mate again")

    # ── Predation ────────────────────────────────────────────────────────────
    pred = parser.add_argument_group("predation")
    pred.add_argument("--predator-threshold", type=float, default=defaults.PREDATOR_THRESHOLD,
                      help="aggression trait above which a creature becomes a predator")
    pred.add_argument("--predation-radius",   type=float, default=defaults.PREDATION_RADIUS,
                      help="kill range (× size trait)")

    # ── Aging ────────────────────────────────────────────────────────────────
    aging = parser.add_argument_group("aging")
    aging.add_argument("--base-max-age", type=int, default=defaults.BASE_MAX_AGE,
                       help="lifespan in steps for aggression=0, size=0.5")
    aging.add_argument("--min-max-age",  type=int, default=defaults.MIN_MAX_AGE,
                       help="minimum lifespan regardless of traits")

    # ── Speciation ───────────────────────────────────────────────────────────
    spec = parser.add_argument_group("speciation")
    spec.add_argument("--species-threshold", type=float, default=defaults.SPECIES_THRESHOLD,
                      help="NEAT compatibility distance cutoff")
    spec.add_argument("--species-prune",     type=int,   default=defaults.SPECIES_PRUNE_INTERVAL,
                      help="steps between empty-species pruning")

    # ── Mutation rates ───────────────────────────────────────────────────────
    mut = parser.add_argument_group("mutation rates")
    mut.add_argument("--conn-add-rate",  type=float, default=defaults.CONN_ADD_RATE)
    mut.add_argument("--conn-del-rate",  type=float, default=defaults.CONN_DELETE_RATE)
    mut.add_argument("--node-add-rate",  type=float, default=defaults.NODE_ADD_RATE)
    mut.add_argument("--node-del-rate",  type=float, default=defaults.NODE_DELETE_RATE)

    args = parser.parse_args()

    # ── Build Config from parsed args ────────────────────────────────────────
    cfg = Config(
        WORLD_W=args.world_w,
        WORLD_H=args.world_h,
        N_MAX=args.n_max,
        N_FOOD=args.n_food,
        MAX_NODES=args.max_nodes,
        MAX_CONNS=args.max_conns,
        INIT_ENERGY=args.init_energy,
        MAX_ENERGY=args.max_energy,
        FOOD_ENERGY=args.food_energy,
        BASE_ENERGY_DECAY=args.energy_decay,
        PREDATION_ENERGY=args.predation_energy,
        MATING_COST=args.mating_cost,
        MAX_SPEED=args.max_speed,
        MAX_ROT=args.max_rot,
        EAT_RADIUS=args.eat_radius,
        MATE_SIGNAL_THRESHOLD=args.mate_signal,
        MATE_ENERGY_THRESHOLD=args.mate_energy,
        MATE_PROXIMITY=args.mate_proximity,
        MATE_COOLDOWN=args.mate_cooldown,
        PREDATOR_THRESHOLD=args.predator_threshold,
        PREDATION_RADIUS=args.predation_radius,
        BASE_MAX_AGE=args.base_max_age,
        MIN_MAX_AGE=args.min_max_age,
        SPECIES_THRESHOLD=args.species_threshold,
        SPECIES_PRUNE_INTERVAL=args.species_prune,
        CONN_ADD_RATE=args.conn_add_rate,
        CONN_DELETE_RATE=args.conn_del_rate,
        NODE_ADD_RATE=args.node_add_rate,
        NODE_DELETE_RATE=args.node_del_rate,
    )

    # ── World setup ──────────────────────────────────────────────────────────
    print(f"Initializing world  (seed={args.seed}, init_pop={args.init_pop}) …")
    world = World(seed=args.seed, cfg=cfg)
    world._initialize_population(args.init_pop)
    print(
        f"Population ready: {world.alive.sum()} creatures, "
        f"{len(world.species_tracker.species_centers)} species"
    )

    # ── Visualization setup ──────────────────────────────────────────────────
    from viz import TerminalStats
    terminal = TerminalStats(print_interval=args.log_interval)
    renderer = None

    if not args.headless:
        try:
            from viz import PygameRenderer
            renderer = PygameRenderer(world_w=cfg.WORLD_W, world_h=cfg.WORLD_H)
        except ImportError as exc:
            print(f"Warning: pygame unavailable ({exc}). Running headless.")

    # ── JIT warm-up ──────────────────────────────────────────────────────────
    print("Compiling JIT functions (batch inference, reproduce, traits, distance) …")
    t0 = time.time()
    world.warm_up()
    print(f"Compiled in {time.time() - t0:.1f} s. Starting main loop …")

    # ── Main loop ────────────────────────────────────────────────────────────
    frame_budget = 1.0 / args.target_fps
    running      = True
    total_births = 0
    total_deaths = 0
    fps_ema      = args.target_fps

    try:
        while running:
            t_start    = time.time()
            last_stats = {}

            for _ in range(args.steps_per_frame):
                last_stats    = world.step()
                total_births += last_stats.get("new_births", 0)
                total_deaths += last_stats.get("new_deaths", 0)

            summary = {
                "alive_count":   last_stats.get("alive_count", 0),
                "species_count": last_stats.get("species_count", 0),
                "total_births":  total_births,
                "total_deaths":  total_deaths,
                "fps":           fps_ema,
            }

            if renderer is not None:
                render_data                   = world.get_render_data()
                render_data["stats"]          = summary
                render_data["species_colors"] = renderer._species_colors
                running = renderer.render(render_data)

            terminal.update(world.step_count, summary)

            elapsed = time.time() - t_start
            fps_ema = 0.9 * fps_ema + 0.1 * (1.0 / max(elapsed, 1e-6))
            sleep_t = frame_budget - elapsed
            if sleep_t > 0:
                time.sleep(sleep_t)

    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        if renderer is not None:
            renderer.close()
        print(f"\n── Simulation ended at step {world.step_count:,} ──")
        print(f"Total births : {total_births:,}")
        print(f"Total deaths : {total_deaths:,}")
        print(
            f"Final alive  : {world.alive.sum()}  "
            f"species: {len(world.species_tracker.species_centers)}"
        )


if __name__ == "__main__":
    main()
