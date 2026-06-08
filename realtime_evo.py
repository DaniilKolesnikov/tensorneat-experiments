import os
import sys
from dataclasses import dataclass

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "tensorneat", "src"))

import numpy as np
import jax
import jax.numpy as jnp

from tensorneat.genome import DefaultGenome
from tensorneat.genome.gene import DefaultNode, DefaultConn
from tensorneat.genome.operations import DefaultMutation, DefaultCrossover, DefaultDistance
from tensorneat.common import State, ACT, AGG

@dataclass
class Configuration:
    # ── World constants ───────────────────────────────────────────────────────────
    WORLD_W = 800.0
    WORLD_H = 800.0
    N_MAX   = 600
    N_FOOD  = 600   # generous density so random-brain creatures can still survive

    # ── Neural network dims ───────────────────────────────────────────────────────
    N_INPUTS  = 13   # food×5, creature×5, self×3
    N_OUTPUTS = 6    # speed, angular_vel, mate_signal, trait_aggression, trait_speed_mul, trait_size
    MAX_NODES = 30
    MAX_CONNS = 150  # initial topology: 13×6=78 conns; leaves ~72 mutation slots

    # ── Energy ────────────────────────────────────────────────────────────────────
    INIT_ENERGY       = 80.0
    MAX_ENERGY        = 120.0
    FOOD_ENERGY       = 20.0
    BASE_ENERGY_DECAY = 0.12   # per step, scaled by size^1.5
    PREDATION_ENERGY  = 25.0
    MATING_COST       = 25.0

    # ── Movement ──────────────────────────────────────────────────────────────────
    MAX_SPEED  = 3.0
    MAX_ROT    = 0.35
    EAT_RADIUS = 3.5  # scaled by size

    # ── Mating ────────────────────────────────────────────────────────────────────
    MATE_SIGNAL_THRESHOLD = 0.6   # lower bar so random-brain creatures can also reproduce
    MATE_ENERGY_THRESHOLD = 35.0
    MATE_PROXIMITY        = 25.0
    MATE_COOLDOWN         = 150

    # ── Predation ────────────────────────────────────────────────────────────────
    PREDATOR_THRESHOLD = 0.6
    PREDATION_RADIUS   = 5.0

    # ── Aging ────────────────────────────────────────────────────────────────────
    BASE_MAX_AGE = 8000   # max_age = BASE_MAX_AGE / (1 + aggression * size)
    MIN_MAX_AGE  = 500

    # ── Speciation ────────────────────────────────────────────────────────────────
    SPECIES_THRESHOLD      = 3.0
    SPECIES_PRUNE_INTERVAL = 1000


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -15.0, 15.0)))


class SpeciesTracker:
    def __init__(self, genome: DefaultGenome, genome_state: State, threshold: float,
                 distance_fn=None):
        self.genome       = genome
        self.genome_state = genome_state
        self.threshold    = threshold
        self._distance_fn = distance_fn  # optional JIT-compiled distance function
        self.species_centers: dict[int, tuple] = {}
        self.next_id = 0

    def assign_species(self, nodes, conns) -> int:
        best_id   = -1
        best_dist = float("inf")
        for sid, (cnodes, cconns) in self.species_centers.items():
            if self._distance_fn is not None:
                d = float(self._distance_fn(nodes, conns, cnodes, cconns))
            else:
                d = float(self.genome.execute_distance(
                    self.genome_state, nodes, conns, cnodes, cconns
                ))
            if d < best_dist:
                best_dist = d
                best_id   = sid
        if best_dist < self.threshold:
            return best_id
        new_id = self.next_id
        self.next_id += 1
        self.species_centers[new_id] = (nodes, conns)
        return new_id

    def prune_empty(self, alive_species_ids: np.ndarray):
        active = set(alive_species_ids.tolist())
        for sid in list(self.species_centers.keys()):
            if sid not in active:
                del self.species_centers[sid]


class World:
    def __init__(self, seed: int = 42):
        self._rng      = np.random.default_rng(seed)
        self._jax_key  = jax.random.PRNGKey(seed)
        self.step_count           = 0
        self._births_this_step    = 0
        self._deaths_this_step    = 0

        config = Configuration()  # for IDE auto-completion; not strictly needed

        # ── TensorNEAT setup ────────────────────────────────────────────────
        self.genome = DefaultGenome(
            num_inputs=config.N_INPUTS,
            num_outputs=config.N_OUTPUTS,
            max_nodes=config.MAX_NODES,
            max_conns=config.MAX_CONNS,
            output_transform=None,   # we apply tanh/sigmoid manually per output
            node_gene=DefaultNode(
                activation_options=[ACT.tanh, ACT.sigmoid, ACT.relu, ACT.identity],
                aggregation_options=[AGG.sum],
            ),
            conn_gene=DefaultConn(),
            mutation=DefaultMutation(conn_add=0.3, conn_delete=0.15,
                                      node_add=0.1, node_delete=0.05),
            crossover=DefaultCrossover(),
            distance=DefaultDistance(compatibility_disjoint=1.0, compatibility_weight=0.4),
        )
        self.genome_state = self.genome.setup(State())

        base_nodes_jax, base_conns_jax = self.genome.initialize(
            self.genome_state, jax.random.PRNGKey(0)
        )
        self._base_nodes_np = np.array(base_nodes_jax)   # (MAX_NODES, 5)
        self._base_conns_np = np.array(base_conns_jax)   # (MAX_CONNS, 3)

        # node key counter: initial nodes are 0..N_INPUTS+N_OUTPUTS-1
        self.next_node_key = config.N_INPUTS + config.N_OUTPUTS  # = 19
        self.next_conn_key = 0  # DefaultConn has no historical_marker, so not used

        # ── Population arrays (numpy for mutable indexing) ──────────────────
        self.all_nodes_np = np.tile(self._base_nodes_np[np.newaxis], (N_MAX, 1, 1)).copy()
        self.all_conns_np = np.tile(self._base_conns_np[np.newaxis], (N_MAX, 1, 1)).copy()

        self.positions        = np.zeros((config.N_MAX, 2),  dtype=np.float32)
        self.angles           = np.zeros(config.N_MAX,        dtype=np.float32)
        self.energies         = np.zeros(config.N_MAX,        dtype=np.float32)
        self.ages             = np.zeros(config.N_MAX,        dtype=np.int32)
        self.max_ages         = np.full(config.N_MAX, config.BASE_MAX_AGE, dtype=np.int32)
        self.alive            = np.zeros(config.N_MAX,        dtype=bool)
        self.species_ids      = np.full(config.N_MAX, -1,     dtype=np.int32)
        self.traits           = np.zeros((config.N_MAX, 3),   dtype=np.float32)
        self.mating_cooldowns = np.zeros(config.N_MAX,        dtype=np.int32)

        self.food_positions = self._rng.uniform(
            [0.0, 0.0], [config.WORLD_W, config.WORLD_H], (config.N_FOOD, 2)
        ).astype(np.float32)
        self.food_alive = np.ones(config.N_FOOD, dtype=bool)

        self.species_tracker = SpeciesTracker(
            self.genome, self.genome_state, config.SPECIES_THRESHOLD
        )

        # ── JIT-compiled functions (static shapes → compile once) ────────────
        _genome       = self.genome
        _genome_state = self.genome_state

        @jax.jit
        def _batch_infer(all_nodes, all_conns, all_inputs):
            all_transformed = jax.vmap(
                _genome.transform, in_axes=(None, 0, 0)
            )(_genome_state, all_nodes, all_conns)
            return jax.vmap(
                _genome.forward, in_axes=(None, 0, 0)
            )(_genome_state, all_transformed, all_inputs)

        @jax.jit
        def _jit_reproduce(nodes_w, conns_w, nodes_l, conns_l, key, new_node_key, new_conn_keys):
            k_cross, k_mutate = jax.random.split(key)
            cn, cc = _genome.execute_crossover(
                _genome_state, k_cross, nodes_w, conns_w, nodes_l, conns_l
            )
            cn, cc = _genome.execute_mutation(
                _genome_state, k_mutate, cn, cc, new_node_key, new_conn_keys
            )
            return cn, cc

        # Single-genome forward pass with zero inputs (for trait reading at birth)
        _zero_input = jnp.zeros(N_INPUTS)

        @jax.jit
        def _jit_trait_infer(nodes, conns):
            transformed = _genome.transform(_genome_state, nodes, conns)
            return _genome.forward(_genome_state, transformed, _zero_input)

        @jax.jit
        def _jit_distance(nodes1, conns1, nodes2, conns2):
            return _genome.execute_distance(_genome_state, nodes1, conns1, nodes2, conns2)

        self._batch_infer     = _batch_infer
        self._jit_reproduce   = _jit_reproduce
        self._jit_trait_infer = _jit_trait_infer
        self._jit_distance    = _jit_distance
        # Wire JIT distance into species tracker after functions are defined
        self.species_tracker._distance_fn = _jit_distance

    # ────────────────────────────────────────────────────────────────────────
    # JIT warm-up
    # ────────────────────────────────────────────────────────────────────────

    def warm_up(self):
        """Pre-compile all JIT functions so the main loop has no compilation spikes."""
        nodes_j = jnp.array(self._base_nodes_np)
        conns_j = jnp.array(self._base_conns_np)
        key     = jax.random.PRNGKey(0)
        nk      = jnp.array(float(N_INPUTS + N_OUTPUTS), dtype=jnp.float32)
        ck      = jnp.array([0.0, 1.0, 2.0], dtype=jnp.float32)

        # batch_infer (already triggered by first step, but call explicitly)
        dummy_inputs = jnp.zeros((N_MAX, N_INPUTS))
        all_n = jnp.tile(nodes_j[np.newaxis], (N_MAX, 1, 1))
        all_c = jnp.tile(conns_j[np.newaxis], (N_MAX, 1, 1))
        self._batch_infer(all_n, all_c, dummy_inputs).block_until_ready()

        # jit_reproduce
        self._jit_reproduce(
            nodes_j, conns_j, nodes_j, conns_j, key, nk, ck
        )[0].block_until_ready()

        # jit_trait_infer
        self._jit_trait_infer(nodes_j, conns_j).block_until_ready()

        # jit_distance
        self._jit_distance(nodes_j, conns_j, nodes_j, conns_j).block_until_ready()

    # ────────────────────────────────────────────────────────────────────────
    # Initialization
    # ────────────────────────────────────────────────────────────────────────

    def _initialize_population(self, n: int):
        self._jax_key, *keys = jax.random.split(self._jax_key, n + 1)
        for i in range(n):
            nodes, conns = self.genome.initialize(self.genome_state, keys[i])
            self.all_nodes_np[i] = np.array(nodes)
            self.all_conns_np[i] = np.array(conns)

            aggression, speed_mul, size = self._read_traits_at_birth(i)
            self.traits[i] = [aggression, speed_mul, size]
            self.max_ages[i] = max(
                MIN_MAX_AGE,
                int(BASE_MAX_AGE / max(0.5, 1.0 + aggression * size))
            )
            self.positions[i] = self._rng.uniform(
                [0.0, 0.0], [WORLD_W, WORLD_H]
            ).astype(np.float32)
            self.angles[i]  = float(self._rng.uniform(0.0, 2.0 * np.pi))
            self.energies[i] = INIT_ENERGY
            self.ages[i]    = 0
            self.alive[i]   = True
            self.species_ids[i] = self.species_tracker.assign_species(nodes, conns)

        # Update node key counter from actual max key in population
        live_nodes = self.all_nodes_np[:n, :, 0]  # (n, MAX_NODES)
        valid_mask = ~np.isnan(live_nodes)
        if valid_mask.any():
            self.next_node_key = int(live_nodes[valid_mask].max()) + 1

    # ────────────────────────────────────────────────────────────────────────
    # Trait reading
    # ────────────────────────────────────────────────────────────────────────

    def _read_traits_at_birth(self, slot: int) -> tuple[float, float, float]:
        nodes = jnp.array(self.all_nodes_np[slot])
        conns = jnp.array(self.all_conns_np[slot])
        raw = np.array(self._jit_trait_infer(nodes, conns))
        aggression = float(_sigmoid(raw[3:4])[0])                       # [0, 1]
        speed_mul  = float(0.5 + _sigmoid(raw[4:5])[0])                 # [0.5, 1.5]
        size       = float(0.5 + 1.5 * _sigmoid(raw[5:6])[0])           # [0.5, 2.0]
        return aggression, speed_mul, size

    # ────────────────────────────────────────────────────────────────────────
    # Sensory inputs (vectorized)
    # ────────────────────────────────────────────────────────────────────────

    def _compute_sensory_inputs(self) -> np.ndarray:
        inputs    = np.zeros((N_MAX, N_INPUTS), dtype=np.float32)
        alive_idx = np.where(self.alive)[0]
        if len(alive_idx) == 0:
            return inputs

        diag      = np.sqrt(WORLD_W ** 2 + WORLD_H ** 2)
        alive_pos = self.positions[alive_idx]  # (A, 2)

        # ── Food inputs ──────────────────────────────────────────────────
        food_alive_pos = self.food_positions[self.food_alive]
        if len(food_alive_pos) >= 1:
            # (A, F, 2): direction from creature i to food f
            fd = food_alive_pos[np.newaxis, :, :] - alive_pos[:, np.newaxis, :]
            fd[:, :, 0] -= WORLD_W * np.round(fd[:, :, 0] / WORLD_W)
            fd[:, :, 1] -= WORLD_H * np.round(fd[:, :, 1] / WORLD_H)
            fdists = np.linalg.norm(fd, axis=2)  # (A, F)

            sorted_f = np.argsort(fdists, axis=1)
            idx1 = sorted_f[:, 0]
            arange_a = np.arange(len(alive_idx))

            d1    = fd[arange_a, idx1]         # (A, 2)
            dist1 = fdists[arange_a, idx1]     # (A,)
            inputs[alive_idx, 0] = d1[:, 0] / WORLD_W
            inputs[alive_idx, 1] = d1[:, 1] / WORLD_H
            inputs[alive_idx, 2] = dist1 / diag

            if len(food_alive_pos) >= 2:
                idx2 = sorted_f[:, 1]
                d2   = fd[arange_a, idx2]
                inputs[alive_idx, 3] = d2[:, 0] / WORLD_W
                inputs[alive_idx, 4] = d2[:, 1] / WORLD_H

        # ── Creature inputs ───────────────────────────────────────────────
        if len(alive_idx) > 1:
            # (A, A, 2): direction from i to j
            cd = alive_pos[np.newaxis, :, :] - alive_pos[:, np.newaxis, :]
            cd[:, :, 0] -= WORLD_W * np.round(cd[:, :, 0] / WORLD_W)
            cd[:, :, 1] -= WORLD_H * np.round(cd[:, :, 1] / WORLD_H)
            cdists = np.linalg.norm(cd, axis=2)  # (A, A)
            np.fill_diagonal(cdists, np.inf)
            nearest_local = np.argmin(cdists, axis=1)  # (A,) index into alive_idx

            nearest_global  = alive_idx[nearest_local]
            arange_a        = np.arange(len(alive_idx))
            dc              = cd[arange_a, nearest_local]  # (A, 2)
            dist_c          = cdists[arange_a, nearest_local]

            inputs[alive_idx, 5] = dc[:, 0] / WORLD_W
            inputs[alive_idx, 6] = dc[:, 1] / WORLD_H
            inputs[alive_idx, 7] = dist_c / diag
            inputs[alive_idx, 8] = self.energies[nearest_global] / MAX_ENERGY
            inputs[alive_idx, 9] = self.traits[nearest_global, 0]  # aggression

        # ── Self inputs ───────────────────────────────────────────────────
        inputs[alive_idx, 10] = self.energies[alive_idx] / MAX_ENERGY
        inputs[alive_idx, 11] = np.cos(self.angles[alive_idx])
        inputs[alive_idx, 12] = np.sin(self.angles[alive_idx])

        return inputs

    # ────────────────────────────────────────────────────────────────────────
    # Main step
    # ────────────────────────────────────────────────────────────────────────

    def step(self) -> dict:
        self.step_count        += 1
        self._births_this_step  = 0
        self._deaths_this_step  = 0

        # ── 1. Sensory inputs + batch NN inference ──────────────────────
        inputs_np  = self._compute_sensory_inputs()
        raw        = np.array(self._batch_infer(
            jnp.array(self.all_nodes_np),
            jnp.array(self.all_conns_np),
            jnp.array(inputs_np),
        ))

        speed_frac  = np.tanh(raw[:, 0])        # (N_MAX,) in [-1, 1]
        angular_vel = np.tanh(raw[:, 1])         # (N_MAX,) in [-1, 1]
        mate_signal = _sigmoid(raw[:, 2])        # (N_MAX,) in [0, 1]

        mask = self.alive

        # ── 2. Movement ──────────────────────────────────────────────────
        speeds = speed_frac * MAX_SPEED * self.traits[:, 1]
        self.angles[mask] = (self.angles[mask] + angular_vel[mask] * MAX_ROT) % (2.0 * np.pi)
        dx = np.cos(self.angles) * speeds
        dy = np.sin(self.angles) * speeds
        self.positions[mask, 0] = (self.positions[mask, 0] + dx[mask]) % WORLD_W
        self.positions[mask, 1] = (self.positions[mask, 1] + dy[mask]) % WORLD_H

        # ── 3. Energy decay ───────────────────────────────────────────────
        self.energies[mask] -= (BASE_ENERGY_DECAY * self.traits[mask, 2] ** 1.5)

        # ── 4. Age increment + old age death ──────────────────────────────
        self.ages[mask] += 1
        aged_out = np.where(mask & (self.ages >= self.max_ages))[0]
        self._kill_creatures(aged_out)

        # ── 5. Food eating ────────────────────────────────────────────────
        alive_idx = np.where(self.alive)[0]
        if len(alive_idx) > 0:
            food_alive_idx = np.where(self.food_alive)[0]
            if len(food_alive_idx) > 0:
                alive_pos  = self.positions[alive_idx]            # (A, 2)
                food_pos_f = self.food_positions[food_alive_idx]  # (F, 2)
                d = food_pos_f[np.newaxis, :, :] - alive_pos[:, np.newaxis, :]
                d[:, :, 0] -= WORLD_W * np.round(d[:, :, 0] / WORLD_W)
                d[:, :, 1] -= WORLD_H * np.round(d[:, :, 1] / WORLD_H)
                dists   = np.linalg.norm(d, axis=2)               # (A, F)
                radii   = EAT_RADIUS * self.traits[alive_idx, 2]  # (A,)
                can_eat = dists < radii[:, np.newaxis]             # (A, F)
                for fi_local in np.where(can_eat.any(axis=0))[0]:
                    eater_local = np.argmax(can_eat[:, fi_local])
                    eater = alive_idx[eater_local]
                    fi    = food_alive_idx[fi_local]
                    self.food_alive[fi] = False
                    self.energies[eater] = min(self.energies[eater] + FOOD_ENERGY, MAX_ENERGY)

        # ── 6. Predation ──────────────────────────────────────────────────
        alive_idx = np.where(self.alive)[0]
        if len(alive_idx) > 1:
            aggr     = self.traits[:, 0]
            pred_idx = np.where(self.alive & (aggr > PREDATOR_THRESHOLD))[0]
            if len(pred_idx) > 0:
                alive_pos = self.positions[alive_idx]
                pred_pos  = self.positions[pred_idx]
                # (P, A, 2) direction from predator to all alive
                pd = alive_pos[np.newaxis, :, :] - pred_pos[:, np.newaxis, :]
                pd[:, :, 0] -= WORLD_W * np.round(pd[:, :, 0] / WORLD_W)
                pd[:, :, 1] -= WORLD_H * np.round(pd[:, :, 1] / WORLD_H)
                pdists = np.linalg.norm(pd, axis=2)  # (P, A)

                to_kill: list[int] = []
                for pi_local, pi in enumerate(pred_idx):
                    kill_r  = PREDATION_RADIUS * self.traits[pi, 2]
                    in_range = pdists[pi_local] < kill_r
                    lower_a  = aggr[alive_idx] < aggr[pi]
                    not_self = alive_idx != pi
                    targets  = np.where(in_range & lower_a & not_self)[0]
                    if len(targets) > 0:
                        victim = int(alive_idx[targets[0]])
                        if victim not in to_kill:
                            to_kill.append(victim)
                            self.energies[pi] = min(
                                self.energies[pi] + PREDATION_ENERGY, MAX_ENERGY
                            )
                self._kill_creatures(to_kill)

        # ── 7. Starvation death ───────────────────────────────────────────
        starved = np.where(self.alive & (self.energies <= 0))[0]
        self._kill_creatures(starved)

        # ── 8. Food respawn ───────────────────────────────────────────────
        dead_food = np.where(~self.food_alive)[0]
        if len(dead_food) > 0:
            new_pos = self._rng.uniform(
                [0.0, 0.0], [WORLD_W, WORLD_H], (len(dead_food), 2)
            ).astype(np.float32)
            self.food_positions[dead_food] = new_pos
            self.food_alive[dead_food]     = True

        # ── 9. Mating ─────────────────────────────────────────────────────
        self.mating_cooldowns[self.alive] = np.maximum(
            0, self.mating_cooldowns[self.alive] - 1
        )
        self._attempt_mating(mate_signal)

        # ── 10. Periodic species pruning ──────────────────────────────────
        if self.step_count % SPECIES_PRUNE_INTERVAL == 0:
            self.species_tracker.prune_empty(self.species_ids[self.alive])

        return self._collect_stats()

    # ────────────────────────────────────────────────────────────────────────
    # Death handling
    # ────────────────────────────────────────────────────────────────────────

    def _kill_creatures(self, indices):
        for i in indices:
            i = int(i)
            if self.alive[i]:
                self.alive[i]         = False
                self._deaths_this_step += 1
                # Reset slot to base genome so JAX vmap never sees all-NaN
                self.all_nodes_np[i]  = self._base_nodes_np
                self.all_conns_np[i]  = self._base_conns_np

    # ────────────────────────────────────────────────────────────────────────
    # Mating
    # ────────────────────────────────────────────────────────────────────────

    def _attempt_mating(self, mate_signal: np.ndarray):
        alive_idx = np.where(self.alive)[0]
        if len(alive_idx) < 2:
            return

        candidates = alive_idx[
            (mate_signal[alive_idx] > MATE_SIGNAL_THRESHOLD) &
            (self.energies[alive_idx] > MATE_ENERGY_THRESHOLD) &
            (self.mating_cooldowns[alive_idx] == 0)
        ]
        if len(candidates) < 2:
            return

        # Vectorized proximity + species check
        cpos = self.positions[candidates]
        d    = cpos[:, np.newaxis, :] - cpos[np.newaxis, :, :]
        d[:, :, 0] -= WORLD_W * np.round(d[:, :, 0] / WORLD_W)
        d[:, :, 1] -= WORLD_H * np.round(d[:, :, 1] / WORLD_H)
        pair_dists   = np.linalg.norm(d, axis=2)

        species_same = (
            self.species_ids[candidates][:, np.newaxis] ==
            self.species_ids[candidates][np.newaxis, :]
        )
        valid      = np.triu(pair_dists < MATE_PROXIMITY, k=1) & species_same
        pair_indices = np.argwhere(valid)

        used: set[int] = set()
        for ai_local, bi_local in pair_indices:
            ai = int(candidates[ai_local])
            bi = int(candidates[bi_local])
            if ai in used or bi in used:
                continue
            if self._reproduce(ai, bi):
                used.add(ai)
                used.add(bi)

    def _reproduce(self, slot_a: int, slot_b: int) -> bool:
        dead_slots = np.where(~self.alive)[0]
        if len(dead_slots) == 0:
            return False
        child_slot = int(dead_slots[0])

        # Deduct mating cost
        self.energies[slot_a] -= MATING_COST
        self.energies[slot_b] -= MATING_COST
        if self.energies[slot_a] <= 0:
            self._kill_creatures([slot_a])
        if self.energies[slot_b] <= 0:
            self._kill_creatures([slot_b])

        # Higher-energy parent is "winner" (required by DefaultCrossover)
        winner, loser = (slot_a, slot_b) if self.energies[slot_a] >= self.energies[slot_b] \
                        else (slot_b, slot_a)

        w_nodes = jnp.array(self.all_nodes_np[winner])
        w_conns = jnp.array(self.all_conns_np[winner])
        l_nodes = jnp.array(self.all_nodes_np[loser])
        l_conns = jnp.array(self.all_conns_np[loser])

        self._jax_key, k = jax.random.split(self._jax_key)
        new_node_key  = jnp.array(self.next_node_key, dtype=jnp.float32)
        new_conn_keys = jnp.array(
            [self.next_conn_key, self.next_conn_key + 1, self.next_conn_key + 2],
            dtype=jnp.float32,
        )
        self.next_node_key += 1
        self.next_conn_key += 3

        child_nodes, child_conns = self._jit_reproduce(
            w_nodes, w_conns, l_nodes, l_conns, k, new_node_key, new_conn_keys
        )

        # Store back as numpy
        self.all_nodes_np[child_slot] = np.array(child_nodes)
        self.all_conns_np[child_slot] = np.array(child_conns)

        # Read heritable traits via zero-input forward pass
        aggression, speed_mul, size = self._read_traits_at_birth(child_slot)
        self.traits[child_slot] = [aggression, speed_mul, size]
        self.max_ages[child_slot] = max(
            MIN_MAX_AGE,
            int(BASE_MAX_AGE / max(0.5, 1.0 + aggression * size))
        )

        self.species_ids[child_slot] = self.species_tracker.assign_species(child_nodes, child_conns)

        spawn_offset = self._rng.uniform(-5.0, 5.0, 2).astype(np.float32)
        self.positions[child_slot]  = (self.positions[winner] + spawn_offset) % np.array([WORLD_W, WORLD_H])
        self.angles[child_slot]     = float(self._rng.uniform(0.0, 2.0 * np.pi))
        self.energies[child_slot]   = INIT_ENERGY
        self.ages[child_slot]       = 0
        self.alive[child_slot]      = True

        self.mating_cooldowns[child_slot] = MATE_COOLDOWN
        self.mating_cooldowns[slot_a]     = MATE_COOLDOWN
        self.mating_cooldowns[slot_b]     = MATE_COOLDOWN

        self._births_this_step += 1
        return True

    # ────────────────────────────────────────────────────────────────────────
    # Data export
    # ────────────────────────────────────────────────────────────────────────

    def get_render_data(self) -> dict:
        return {
            "positions":      self.positions.copy(),
            "angles":         self.angles.copy(),
            "energies":       self.energies.copy(),
            "alive":          self.alive.copy(),
            "species_ids":    self.species_ids.copy(),
            "traits":         self.traits.copy(),
            "food_positions": self.food_positions.copy(),
            "food_alive":     self.food_alive.copy(),
            "step_count":     self.step_count,
        }

    def _collect_stats(self) -> dict:
        return {
            "new_births":    self._births_this_step,
            "new_deaths":    self._deaths_this_step,
            "alive_count":   int(self.alive.sum()),
            "species_count": len(self.species_tracker.species_centers),
        }
