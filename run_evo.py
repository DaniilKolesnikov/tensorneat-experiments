#!/usr/bin/env python3
"""Entry point for the real-time NEAT evolution simulation."""

import argparse
import time
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "tensorneat", "src"))

from realtime_evo import World, WORLD_W, WORLD_H


def main():
    parser = argparse.ArgumentParser(description="Real-time NEAT evolution simulation")
    parser.add_argument("--seed",            type=int,   default=42,
                        help="Random seed (default: 42)")
    parser.add_argument("--init-pop",        type=int,   default=150,
                        help="Initial population size (default: 150)")
    parser.add_argument("--headless",        action="store_true",
                        help="Disable pygame visualization (terminal stats only)")
    parser.add_argument("--steps-per-frame", type=int,   default=3,
                        help="Simulation steps per render frame (default: 3)")
    parser.add_argument("--target-fps",      type=float, default=30.0,
                        help="Target render FPS (default: 30)")
    parser.add_argument("--log-interval",    type=int,   default=200,
                        help="Terminal print interval in steps (default: 200)")
    args = parser.parse_args()

    # ── World setup ─────────────────────────────────────────────────────────
    print(f"Initializing world  (seed={args.seed}, init_pop={args.init_pop}) …")
    world = World(seed=args.seed)
    world._initialize_population(args.init_pop)
    print(
        f"Population ready: {world.alive.sum()} creatures, "
        f"{len(world.species_tracker.species_centers)} species"
    )

    # ── Visualization setup ─────────────────────────────────────────────────
    from viz import TerminalStats
    terminal  = TerminalStats(print_interval=args.log_interval)
    renderer  = None

    if not args.headless:
        try:
            from viz import PygameRenderer
            renderer = PygameRenderer(world_w=WORLD_W, world_h=WORLD_H)
        except ImportError as exc:
            print(f"Warning: pygame unavailable ({exc}). Running headless.")

    # ── JIT warm-up ─────────────────────────────────────────────────────────
    print("Compiling JIT functions (batch inference, reproduce, traits, distance) …")
    t0 = time.time()
    world.warm_up()
    print(f"Compiled in {time.time() - t0:.1f} s. Starting main loop …")

    # ── Main loop ───────────────────────────────────────────────────────────
    frame_budget  = 1.0 / args.target_fps
    running       = True
    total_births  = 0
    total_deaths  = 0
    fps_ema       = args.target_fps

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
                render_data               = world.get_render_data()
                render_data["stats"]      = summary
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
