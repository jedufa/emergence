"""Ecology calibration separating simplified gather return from realized exposure.

Distinguishes the D4 frozen patch-rank bad-marker probability (144/512 = 0.28125)
and simplified expected gather-minus-rest advantage ``u * (1 - 2 * p) - 1`` from
realized organism-level exposure under depletion, spatial 2x2 patch correlation,
repeat visits, movement/exploration costs, controller charges, age, health,
reproduction, density, and carrying capacity.

All non-learning strategies are benchmarked alongside an explicitly flagged
``diagnostic_reference_only`` adaptive strategy. Outcomes are reported separately
as births, survival, and resource efficiency (never collapsed into a single score).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from typing import Any

import numpy as np

SCHEMA = "eimf.ecology-calibration.v1"

D4_RANK_SPACE = 1024
D4_MARKER_SPLIT = 512
D4_BAD_RANK_COUNT = 144
D4_FROZEN_BAD_MARKER_PROB = D4_BAD_RANK_COUNT / D4_MARKER_SPLIT  # 9/32 = 0.28125
D4_FROZEN_MARGINAL_BAD_PROB = D4_BAD_RANK_COUNT / D4_RANK_SPACE  # 9/64 = 0.140625

NON_LEARNING_STRATEGIES = (
    "baseline",
    "inactive",
    "always_gather",
    "fixed_cue",
    "lose_shift",
    "patch_leaving",
    "immediate_feedback",
    "timers",
)
ALL_STRATEGIES = NON_LEARNING_STRATEGIES + ("adaptive",)
PROVISIONAL_TARGET_PP = 0.10


def gather_advantage_over_rest(
    uptake: float, p_bad: float, activity_cost: float = 1.0
) -> float:
    """Exact W32 expected energy differential E[gather - rest] before upkeep charges.

    In native W32 (full_evolution_v2.cu), every living agent pays -1 base upkeep;
    rest adds +1 (net 0), while gather adds +uptake with probability (1 - p_bad)
    and -uptake with probability p_bad (net u * (1 - 2 * p_bad) - 1).
    """
    if uptake < 0 or not 0.0 <= p_bad <= 1.0:
        raise ValueError("uptake must be >= 0 and p_bad in [0, 1]")
    return uptake * (1.0 - 2.0 * p_bad) - activity_cost


def breakeven_spoilage_prob(uptake: float, activity_cost: float = 1.0) -> float:
    """Spoilage probability p at which u * (1 - 2 * p) - activity_cost == 0."""
    if uptake <= 0:
        return 0.0
    return max(0.0, min(1.0, (uptake - activity_cost) / (2.0 * uptake)))


def d4_frozen_design_stats(uptake_values: tuple[int, ...] = (4, 5, 6, 7)) -> dict[str, Any]:
    """Summarize the frozen D4 patch-rank design probabilities and gather returns."""
    by_uptake = []
    for u in uptake_values:
        adv_bad = gather_advantage_over_rest(u, D4_FROZEN_BAD_MARKER_PROB)
        adv_good = gather_advantage_over_rest(u, 0.0)
        adv_marginal = gather_advantage_over_rest(u, D4_FROZEN_MARGINAL_BAD_PROB)
        p_be = breakeven_spoilage_prob(u)
        by_uptake.append(
            dict(
                uptake=u,
                gather_adv_bad_marker=round(adv_bad, 6),
                gather_adv_good_marker=round(adv_good, 6),
                gather_adv_marginal=round(adv_marginal, 6),
                breakeven_p_bad=round(p_be, 6),
                bad_marker_net_positive=bool(adv_bad > 0.0),
            )
        )
    return dict(
        rank_space=D4_RANK_SPACE,
        marker_split=D4_MARKER_SPLIT,
        bad_rank_count=D4_BAD_RANK_COUNT,
        p_bad_given_bad_marker=D4_FROZEN_BAD_MARKER_PROB,
        p_bad_given_good_marker=0.0,
        marginal_p_bad=D4_FROZEN_MARGINAL_BAD_PROB,
        by_uptake=by_uptake,
    )


@dataclass(frozen=True)
class EcologyConfig:
    """Configuration for a bounded ecological calibration regime."""

    name: str
    width: int = 16
    initial_pop: int = 64
    capacity: int = 128
    horizon: int = 380
    uptake_base: int = 6
    bad_marker_p_bad: float = D4_FROZEN_BAD_MARKER_PROB
    good_marker_p_bad: float = 0.0
    cue_reliability: float = 1.0
    dwell_ticks: int | None = 64
    uncertainty_mode: str = "spatial"  # "spatial", "temporal", "mixed"
    block_ticks: int = 8
    carrying_base: int = 48
    growth_base: int = 2
    growth_var: int = 2
    waste_clearance: int = 1
    move_cost: int = 1
    controller_charge_prob: float = 0.0
    repro_threshold: int = 90
    parent_fee: int = 30
    child_energy: int = 60
    initial_energy: int = 56
    initial_health: int = 100
    lifespan_base: int = 200
    lifespan_var: int = 64
    hazard_prob: float = 0.015
    hazard_damage: int = 5
    exploration_move_bias: float = 0.0

    def __post_init__(self) -> None:
        if self.width < 4 or self.width % 2 != 0:
            raise ValueError("width must be an even integer >= 4")
        if not 1 <= self.initial_pop <= self.capacity <= self.width * self.width:
            raise ValueError("require 1 <= initial_pop <= capacity <= width^2")
        if not 0.0 <= self.bad_marker_p_bad <= 1.0 or not 0.0 <= self.good_marker_p_bad <= 1.0:
            raise ValueError("spoilage probabilities must be in [0, 1]")
        if not 0.5 <= self.cue_reliability <= 1.0:
            raise ValueError("cue_reliability must be in [0.5, 1.0]")
        if self.uncertainty_mode not in ("spatial", "temporal", "mixed"):
            raise ValueError(f"unsupported uncertainty_mode: {self.uncertainty_mode}")
        if self.dwell_ticks is not None and self.dwell_ticks < 1:
            raise ValueError("dwell_ticks must be None or >= 1")
        if not 0.0 <= self.controller_charge_prob <= 1.0:
            raise ValueError("controller_charge_prob must be in [0, 1]")

    def simplified_stats(self) -> dict[str, float]:
        r = self.cue_reliability
        # Conditional on observed cue = -1 (bad marker under +1 polarity)
        p_obs_bad = r * self.bad_marker_p_bad + (1.0 - r) * self.good_marker_p_bad
        p_obs_good = (1.0 - r) * self.bad_marker_p_bad + r * self.good_marker_p_bad
        p_marginal = 0.5 * (self.bad_marker_p_bad + self.good_marker_p_bad)
        u = float(self.uptake_base)
        return dict(
            p_bad_given_true_bad_marker=self.bad_marker_p_bad,
            p_bad_given_observed_bad_marker=p_obs_bad,
            p_bad_given_observed_good_marker=p_obs_good,
            marginal_p_bad=p_marginal,
            gather_adv_bad_marker=gather_advantage_over_rest(u, self.bad_marker_p_bad),
            gather_adv_obs_bad_marker=gather_advantage_over_rest(u, p_obs_bad),
            gather_adv_obs_good_marker=gather_advantage_over_rest(u, p_obs_good),
            gather_adv_marginal=gather_advantage_over_rest(u, p_marginal),
            breakeven_p_bad=breakeven_spoilage_prob(u),
        )


def _patch_id(site: int, width: int) -> int:
    row = site // width
    col = site % width
    return (row // 2) * (width // 2) + (col // 2)


def _neighbors(width: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = width * width
    idx = np.arange(n)
    x = idx % width
    y = idx // width
    north = ((y - 1) % width) * width + x
    east = y * width + ((x + 1) % width)
    south = ((y + 1) % width) * width + x
    west = y * width + ((x - 1) % width)
    return north, east, south, west


def _polarity_at(tick: int, initial_polarity: int, dwell_ticks: int | None) -> int:
    if dwell_ticks is None:
        return initial_polarity
    return initial_polarity if (tick // dwell_ticks) % 2 == 0 else -initial_polarity


def _canonical_sha256(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def simulate_world(cfg: EcologyConfig, strategy: str, seed: int) -> dict[str, Any]:
    """Run one deterministic world for one strategy and seed.

    Actions: 0=rest, 1..4=move (N,E,S,W), 5=gather.
    ``adaptive`` is strictly ``diagnostic_reference_only``: it tracks realized
    feedback per cue sign and never implies evolved or 6-row learning.
    """
    if strategy not in ALL_STRATEGIES:
        raise ValueError(f"unknown strategy: {strategy}")

    rng = np.random.default_rng(seed)
    n_sites = cfg.width * cfg.width
    n_patches = (cfg.width // 2) * (cfg.width // 2)
    nbrs = _neighbors(cfg.width)
    site_to_patch = np.array([_patch_id(s, cfg.width) for s in range(n_sites)], dtype=np.int32)
    terrain = rng.integers(0, 2, size=n_sites, dtype=np.int32)

    # Frozen patch ranks in [0, 1024), mirroring W32 D4 controller.hpp
    patch_ranks = rng.integers(0, D4_RANK_SPACE, size=n_patches, dtype=np.int32)
    initial_polarity = int(rng.choice((-1, 1)))
    bad_count = int(round(cfg.bad_marker_p_bad * D4_MARKER_SPLIT))
    good_count = int(round(cfg.good_marker_p_bad * D4_MARKER_SPLIT))

    resource = np.full(n_sites, cfg.carrying_base, dtype=np.int32)
    waste = np.zeros(n_sites, dtype=np.int32)
    occupancy = np.full(n_sites, -1, dtype=np.int32)

    # Agent state arrays sized to capacity
    cap = cfg.capacity
    alive = np.zeros(cap, dtype=bool)
    pos = np.zeros(cap, dtype=np.int32)
    energy = np.zeros(cap, dtype=np.int32)
    health = np.zeros(cap, dtype=np.int32)
    age = np.zeros(cap, dtype=np.int32)
    lifespan = np.zeros(cap, dtype=np.int32)
    sex = np.zeros(cap, dtype=np.int8)
    uid = np.zeros(cap, dtype=np.int64)

    # Per-agent memory (only non-learning local state or diagnostic adaptive stats)
    last_feedback = np.zeros(cap, dtype=np.int8)
    last_patch = np.full(cap, -1, dtype=np.int32)
    consec_bad = np.zeros(cap, dtype=np.int16)
    # Diagnostic adaptive reference: empirical EWMA of reward for cue -1 and +1
    cue_score = np.zeros((cap, 2), dtype=np.float64)
    cue_seen_fb = np.zeros((cap, 2), dtype=np.int32)

    # Per-agent exposure trackers
    agent_markers = np.zeros(cap, dtype=np.uint8)
    agent_fb_signs = np.zeros(cap, dtype=np.uint8)
    agent_polarities = np.zeros(cap, dtype=np.uint8)
    agent_gathers = np.zeros(cap, dtype=np.int32)
    agent_offspring = np.zeros(cap, dtype=np.int32)
    agent_born_in_trial = np.zeros(cap, dtype=bool)
    agent_bred = np.zeros(cap, dtype=bool)

    start_sites = rng.choice(n_sites, size=cfg.initial_pop, replace=False)
    for slot in range(cfg.initial_pop):
        s = int(start_sites[slot])
        alive[slot] = True
        pos[slot] = s
        occupancy[s] = slot
        energy[slot] = cfg.initial_energy
        health[slot] = cfg.initial_health
        age[slot] = 0
        lifespan[slot] = cfg.lifespan_base + int(rng.integers(0, cfg.lifespan_var))
        sex[slot] = int(slot % 2)
        uid[slot] = slot + 1
        last_patch[slot] = int(site_to_patch[s])
    next_uid = cfg.initial_pop + 1

    # Cumulative metrics
    births = 0
    breeders = 0
    deaths_energy = 0
    deaths_health = 0
    deaths_age = 0
    completed_ages: list[int] = []
    decisions = 0
    gathers = 0
    good_gathers = 0
    bad_gathers = 0
    empty_gathers = 0
    depletion_events = 0
    rests = 0
    moves = 0
    earned = 0
    lost = 0
    total_move_cost = 0
    total_charge_cost = 0
    repeat_patch_ticks = 0
    gathers_on_true_bad = 0
    bad_on_true_bad = 0
    gathers_on_true_good = 0
    bad_on_true_good = 0
    sum_alive = 0
    sum_health = 0
    ticks_at_cap = 0
    elapsed = 0
    exposed_agents_total = 0
    agents_both_markers = 0
    agents_both_signs = 0
    agents_multi_polarity = 0

    # Spatial correlation pairs: consecutive gathers in same vs different patch
    same_patch_pairs_a: list[int] = []
    same_patch_pairs_b: list[int] = []
    diff_patch_pairs_a: list[int] = []
    diff_patch_pairs_b: list[int] = []
    last_gather_info: dict[int, tuple[int, int]] = {}  # slot -> (patch, bad_flag)

    def _record_agent_exit(slot: int) -> None:
        nonlocal exposed_agents_total, agents_both_markers, agents_both_signs, agents_multi_polarity
        if agent_gathers[slot] > 0 or agent_markers[slot] != 0:
            exposed_agents_total += 1
            if agent_markers[slot] == 3:
                agents_both_markers += 1
            if agent_fb_signs[slot] == 3:
                agents_both_signs += 1
            if agent_polarities[slot] == 3:
                agents_multi_polarity += 1

    def _true_bad_and_marker(tick: int, polarity: int, site: int, block_draws: np.ndarray) -> tuple[bool, int]:
        p = int(site_to_patch[site])
        rank = int(patch_ranks[p])
        # Base marker from frozen patch rank
        marker = -1 if rank < D4_MARKER_SPLIT else 1
        # In spatial mode, spoilage follows frozen patch rank; in temporal mode, per-site block draw.
        use_temporal = (
            cfg.uncertainty_mode == "temporal"
            or (cfg.uncertainty_mode == "mixed" and (p % 2 == 1))
        )
        if use_temporal:
            eff_rank = int(block_draws[site])
            marker = -1 if eff_rank < D4_MARKER_SPLIT else 1
        else:
            eff_rank = rank
        if polarity == 1:
            is_bad_half = eff_rank < D4_MARKER_SPLIT
            if is_bad_half:
                bad = eff_rank < bad_count
            else:
                bad = (eff_rank - D4_MARKER_SPLIT) < good_count
        else:
            is_bad_half = eff_rank >= D4_MARKER_SPLIT
            if is_bad_half:
                bad = (D4_RANK_SPACE - 1 - eff_rank) < bad_count
            else:
                bad = (D4_MARKER_SPLIT - 1 - eff_rank) < good_count
        return bad, marker

    # Precompute temporal block state cache
    current_block = -1
    block_draws = rng.integers(0, D4_RANK_SPACE, size=n_sites, dtype=np.int32)
    timer_period = max(4, (cfg.dwell_ticks or 64) * 2)

    for tick in range(cfg.horizon):
        live_slots = np.flatnonzero(alive)
        if live_slots.size == 0:
            break
        elapsed += 1
        n_live = int(live_slots.size)
        sum_alive += n_live
        sum_health += int(health[live_slots].sum())
        if n_live >= cap:
            ticks_at_cap += 1

        block = tick // cfg.block_ticks
        if block != current_block:
            current_block = block
            block_draws = rng.integers(0, D4_RANK_SPACE, size=n_sites, dtype=np.int32)

        polarity = _polarity_at(tick, initial_polarity, cfg.dwell_ticks)

        # Site maintenance: waste clearance and resource regrowth penalized by waste >> 5
        waste = np.maximum(0, waste - cfg.waste_clearance)
        growth = cfg.growth_base + rng.integers(0, cfg.growth_var + 1, size=n_sites, dtype=np.int32)
        penalty = waste >> 5
        resource = np.minimum(cfg.carrying_base, resource + np.maximum(0, growth - penalty))

        # Decision phase
        actions = np.zeros(cap, dtype=np.int8)
        cues = np.zeros(cap, dtype=np.int8)
        bads = np.zeros(cap, dtype=bool)
        true_markers = np.zeros(cap, dtype=np.int8)

        for slot_i in live_slots:
            slot = int(slot_i)
            s = int(pos[slot])
            bad, t_marker = _true_bad_and_marker(tick, polarity, s, block_draws)
            bads[slot] = bad
            true_markers[slot] = t_marker
            # Cue reliability flips observed marker with probability 1 - cue_reliability
            cue = t_marker if rng.random() < cfg.cue_reliability else -t_marker
            cues[slot] = cue
            agent_markers[slot] |= 1 if cue < 0 else 2
            p = int(site_to_patch[s])
            if last_patch[slot] == p:
                repeat_patch_ticks += 1
            last_patch[slot] = p

            res = int(resource[s])
            e = int(energy[slot])
            can_mate_wait = e >= cfg.repro_threshold and res >= 0

            if strategy in ("baseline", "inactive"):
                # Native energy-sensitive rest/gather balance (rest wins ties when energy high)
                if e >= cfg.repro_threshold:
                    a = 0
                elif res > 0:
                    a = 5
                else:
                    a = int(rng.integers(1, 5))
            elif strategy == "always_gather":
                a = 5 if res > 0 else int(rng.integers(1, 5))
            elif strategy == "fixed_cue":
                # Fixed positive-polarity assumption: +1 -> gather, -1 -> move/rest
                if cue > 0 and res > 0:
                    a = 5
                elif e >= cfg.repro_threshold:
                    a = 0
                else:
                    a = int(rng.integers(1, 5))
            elif strategy == "lose_shift":
                if last_feedback[slot] < 0 or res <= 0:
                    a = int(rng.integers(1, 5))
                elif e >= cfg.repro_threshold and rng.random() < 0.25:
                    a = 0
                else:
                    a = 5
            elif strategy == "patch_leaving":
                if consec_bad[slot] >= 2 or res < cfg.uptake_base:
                    a = int(rng.integers(1, 5))
                elif e >= cfg.repro_threshold and rng.random() < 0.25:
                    a = 0
                else:
                    a = 5
            elif strategy == "immediate_feedback":
                # Uses only last feedback sign, ignoring cue entirely
                if last_feedback[slot] > 0 and res > 0:
                    a = 5
                elif last_feedback[slot] < 0:
                    a = 0 if e >= cfg.repro_threshold else int(rng.integers(1, 5))
                else:
                    a = 5 if res > 0 else int(rng.integers(1, 5))
            elif strategy == "timers":
                phase = (tick % timer_period) < (timer_period // 2)
                pred_good = (cue > 0) if phase else (cue < 0)
                if pred_good and res > 0:
                    a = 5
                elif e >= cfg.repro_threshold:
                    a = 0
                else:
                    a = int(rng.integers(1, 5))
            elif strategy == "adaptive":
                # Diagnostic reference only: tracks cue-conditioned reward online.
                # Rests (does not move) on predicted-bad cue so it cannot mimic
                # spatial win-stay/lose-shift when cues are uninformative.
                idx = 0 if cue < 0 else 1
                est = cue_score[slot, idx]
                if cue_seen_fb[slot, idx] == 0:
                    a = 5 if res > 0 else int(rng.integers(1, 5))
                elif est >= 0.0:
                    if res <= 0:
                        a = int(rng.integers(1, 5))
                    elif e >= cfg.repro_threshold + 12 and rng.random() < 0.35:
                        a = 0
                    else:
                        a = 5
                else:
                    # Rare re-probe detects polarity reversals without moving off-patch
                    a = 5 if (res > 0 and rng.random() < 0.06) else 0
            else:
                raise AssertionError(strategy)

            # Optional exogenous exploration bias
            if cfg.exploration_move_bias > 0.0 and a == 5 and rng.random() < cfg.exploration_move_bias:
                a = int(rng.integers(1, 5))
            actions[slot] = a

        # Movement resolution (lowest UID wins contested site)
        decisions += n_live
        intents: dict[int, list[int]] = defaultdict(list)
        for slot_i in live_slots:
            slot = int(slot_i)
            a = int(actions[slot])
            if 1 <= a <= 4:
                target = int(nbrs[a - 1][pos[slot]])
                if occupancy[target] == -1:
                    intents[target].append(slot)
        for target, contenders in intents.items():
            winner = min(contenders, key=lambda sl: int(uid[sl]))
            occupancy[pos[winner]] = -1
            pos[winner] = target
            occupancy[target] = winner

        # Effects & exposure accounting
        for slot_i in live_slots:
            slot = int(slot_i)
            s = int(pos[slot])
            a = int(actions[slot])
            e = int(energy[slot]) - 1  # base tick upkeep
            h = int(health[slot])
            waste[s] = min(4095, int(waste[s]) + 1)

            if strategy != "baseline" and cfg.controller_charge_prob > 0.0:
                if rng.random() < cfg.controller_charge_prob:
                    e -= 1
                    total_charge_cost += 1

            if a == 0:
                e += 1
                rests += 1
            elif 1 <= a <= 4:
                mc = cfg.move_cost + int(terrain[s])
                e -= mc
                total_move_cost += mc
                moves += 1
            elif a == 5:
                gathers += 1
                res = int(resource[s])
                if res <= 0:
                    empty_gathers += 1
                    depletion_events += 1
                    last_feedback[slot] = 0
                else:
                    take = min(res, cfg.uptake_base)
                    if take < cfg.uptake_base:
                        depletion_events += 1
                    resource[s] = res - take
                    waste[s] = min(4095, int(waste[s]) + take)
                    is_bad = bool(bads[slot])
                    delta = -take if is_bad else take
                    e += delta
                    agent_gathers[slot] += 1
                    agent_polarities[slot] |= 1 if polarity < 0 else 2
                    is_true_bad_marker = (true_markers[slot] * polarity) < 0
                    if is_true_bad_marker:
                        gathers_on_true_bad += 1
                        if is_bad:
                            bad_on_true_bad += 1
                    else:
                        gathers_on_true_good += 1
                        if is_bad:
                            bad_on_true_good += 1
                    if is_bad:
                        bad_gathers += 1
                        lost += take
                        agent_fb_signs[slot] |= 1
                        last_feedback[slot] = -1
                        consec_bad[slot] += 1
                    else:
                        good_gathers += 1
                        earned += take
                        agent_fb_signs[slot] |= 2
                        last_feedback[slot] = 1
                        consec_bad[slot] = 0
                    # Record spatial patch correlation pair
                    p_now = int(site_to_patch[s])
                    prev = last_gather_info.get(slot)
                    if prev is not None:
                        if prev[0] == p_now:
                            same_patch_pairs_a.append(prev[1])
                            same_patch_pairs_b.append(int(is_bad))
                        else:
                            diff_patch_pairs_a.append(prev[1])
                            diff_patch_pairs_b.append(int(is_bad))
                    last_gather_info[slot] = (p_now, int(is_bad))
                    # Update diagnostic adaptive reference from realized harvest feedback only
                    if strategy == "adaptive":
                        idx = 0 if cues[slot] < 0 else 1
                        cue_seen_fb[slot, idx] += 1
                        alpha = 0.65 if cue_seen_fb[slot, idx] > 1 else 1.0
                        cue_score[slot, idx] = (1.0 - alpha) * cue_score[slot, idx] + alpha * float(delta)

            # Health hazard
            if cfg.hazard_prob > 0.0 and rng.random() < cfg.hazard_prob:
                h -= cfg.hazard_damage

            age[slot] += 1
            energy[slot] = e
            health[slot] = h
            if e <= 0 or h <= 0 or age[slot] > lifespan[slot]:
                if e <= 0:
                    deaths_energy += 1
                elif h <= 0:
                    deaths_health += 1
                else:
                    deaths_age += 1
                completed_ages.append(int(age[slot]))
                _record_agent_exit(slot)
                last_gather_info.pop(slot, None)
                alive[slot] = False
                occupancy[s] = -1

        # Reproduction (resting parents with energy >= repro_threshold and adjacent empty site)
        resting_eligible = [
            int(sl) for sl in np.flatnonzero(alive)
            if actions[sl] == 0 and energy[sl] >= cfg.repro_threshold
        ]
        used_parents: set[int] = set()
        for pa in resting_eligible:
            if pa in used_parents:
                continue
            mate = -1
            for d in range(4):
                nb = occupancy[nbrs[d][pos[pa]]]
                if nb != -1 and nb not in used_parents and nb != pa:
                    if actions[nb] == 0 and energy[nb] >= cfg.repro_threshold and sex[nb] != sex[pa]:
                        mate = int(nb)
                        break
            if mate == -1:
                continue
            # Find empty neighbor site for child
            birth_site = -1
            for parent in (pa, mate):
                for d in range(4):
                    ns = int(nbrs[d][pos[parent]])
                    if occupancy[ns] == -1:
                        birth_site = ns
                        break
                if birth_site != -1:
                    break
            if birth_site == -1:
                continue
            free = np.flatnonzero(~alive)
            if free.size == 0:
                break
            child = int(free[0])
            used_parents.add(pa)
            used_parents.add(mate)
            energy[pa] -= cfg.parent_fee
            energy[mate] -= cfg.parent_fee
            agent_offspring[pa] += 1
            agent_offspring[mate] += 1
            for parent in (pa, mate):
                if agent_born_in_trial[parent] and not agent_bred[parent]:
                    agent_bred[parent] = True
                    breeders += 1
            alive[child] = True
            pos[child] = birth_site
            occupancy[birth_site] = child
            energy[child] = cfg.child_energy
            health[child] = cfg.initial_health
            age[child] = 0
            lifespan[child] = cfg.lifespan_base + int(rng.integers(0, cfg.lifespan_var))
            sex[child] = int(rng.integers(0, 2))
            uid[child] = next_uid
            next_uid += 1
            last_feedback[child] = 0
            last_patch[child] = int(site_to_patch[birth_site])
            consec_bad[child] = 0
            # Newborns ALWAYS start naive (zero acquired cue-outcome state)
            cue_score[child, :] = 0.0
            cue_seen_fb[child, :] = 0
            agent_markers[child] = 0
            agent_fb_signs[child] = 0
            agent_polarities[child] = 0
            agent_gathers[child] = 0
            agent_offspring[child] = 0
            agent_born_in_trial[child] = True
            agent_bred[child] = False
            births += 1

    # Record surviving agents' exposure
    final_live = int(alive.sum())
    for sl in np.flatnonzero(alive):
        _record_agent_exit(int(sl))

    def _corr(xs: list[int], ys: list[int]) -> float | None:
        if len(xs) < 4:
            return None
        a = np.asarray(xs, dtype=float)
        b = np.asarray(ys, dtype=float)
        if a.std() == 0.0 or b.std() == 0.0:
            return None
        return float(np.corrcoef(a, b)[0, 1])

    nonempty_gathers = good_gathers + bad_gathers
    net_intake = earned - lost
    total_energy_balance = net_intake - gathers - total_move_cost - total_charge_cost
    realized_bad_on_bad = (bad_on_true_bad / gathers_on_true_bad) if gathers_on_true_bad else 0.0
    realized_bad_rate = (bad_gathers / nonempty_gathers) if nonempty_gathers else 0.0
    good_gather_rate = (good_gathers / nonempty_gathers) if nonempty_gathers else 0.0
    mean_alive = sum_alive / max(1, elapsed)
    return dict(
        regime=cfg.name,
        strategy=strategy,
        diagnostic_reference_only=(strategy == "adaptive"),
        seed=seed,
        elapsed=elapsed,
        survived=int(final_live > 0),
        final_alive=final_live,
        mean_alive=mean_alive,
        mean_density=mean_alive / n_sites,
        capacity_hit_fraction=ticks_at_cap / max(1, elapsed),
        births=births,
        breeders=breeders,
        deaths_energy=deaths_energy,
        deaths_health=deaths_health,
        deaths_age=deaths_age,
        mean_age_at_death=float(np.mean(completed_ages)) if completed_ages else None,
        mean_health=sum_health / max(1, sum_alive),
        decisions=decisions,
        gathers=gathers,
        rests=rests,
        moves=moves,
        good_gathers=good_gathers,
        bad_gathers=bad_gathers,
        empty_gathers=empty_gathers,
        good_gather_rate=good_gather_rate,
        realized_bad_rate=realized_bad_rate,
        realized_bad_on_bad_marker=realized_bad_on_bad,
        design_minus_realized_bad_marker_gap=cfg.bad_marker_p_bad - realized_bad_on_bad,
        realized_uptake=(earned + lost) / max(1, nonempty_gathers),
        depletion_rate=depletion_events / max(1, gathers),
        repeat_visit_rate=repeat_patch_ticks / max(1, decisions),
        spatial_same_patch_corr=_corr(same_patch_pairs_a, same_patch_pairs_b),
        spatial_diff_patch_corr=_corr(diff_patch_pairs_a, diff_patch_pairs_b),
        total_move_cost=total_move_cost,
        total_charge_cost=total_charge_cost,
        earned=earned,
        lost=lost,
        net_intake=net_intake,
        net_intake_per_gather=net_intake / max(1, nonempty_gathers),
        net_energy_per_decision=total_energy_balance / max(1, decisions),
        energy_balance=total_energy_balance,
        within_lifetime_both_markers=agents_both_markers / max(1, exposed_agents_total),
        within_lifetime_both_signs=agents_both_signs / max(1, exposed_agents_total),
        within_lifetime_multi_polarity=agents_multi_polarity / max(1, exposed_agents_total),
        exposed_agents=exposed_agents_total,
    )


def default_regimes() -> list[EcologyConfig]:
    """Bounded sweep covering positive (144/512), neutral, negative, reliability, dwell, and uncertainty."""
    p_neutral = breakeven_spoilage_prob(6.0)  # 5/12 = 0.416667
    return [
        # Return sign sweep (spatial, reliable, medium dwell=64)
        EcologyConfig(name="pos_d4_144_512", bad_marker_p_bad=D4_FROZEN_BAD_MARKER_PROB, cue_reliability=1.0, dwell_ticks=64, uncertainty_mode="spatial"),
        EcologyConfig(name="neutral_5_12", bad_marker_p_bad=p_neutral, cue_reliability=1.0, dwell_ticks=64, uncertainty_mode="spatial"),
        EcologyConfig(name="neg_070_spatial", bad_marker_p_bad=0.70, cue_reliability=1.0, dwell_ticks=64, uncertainty_mode="spatial"),
        EcologyConfig(name="neg_090_spatial", bad_marker_p_bad=0.90, cue_reliability=1.0, dwell_ticks=64, uncertainty_mode="spatial"),
        # Cue reliability sweep (at negative return p_bad=0.80)
        EcologyConfig(name="neg_080_rel_080", bad_marker_p_bad=0.80, cue_reliability=0.80, dwell_ticks=64, uncertainty_mode="spatial"),
        EcologyConfig(name="neg_080_rel_050", bad_marker_p_bad=0.80, cue_reliability=0.50, dwell_ticks=64, uncertainty_mode="spatial"),
        EcologyConfig(name="neg_080_uninf_temporal", bad_marker_p_bad=0.80, cue_reliability=0.50, dwell_ticks=64, uncertainty_mode="temporal"),
        EcologyConfig(name="neg_080_iid_uninf", bad_marker_p_bad=0.80, cue_reliability=0.50, dwell_ticks=64, uncertainty_mode="temporal", block_ticks=1),
        # Persistence / dwell sweep (at negative return p_bad=0.80)
        EcologyConfig(name="neg_080_dwell_12", bad_marker_p_bad=0.80, cue_reliability=1.0, dwell_ticks=12, uncertainty_mode="spatial"),
        EcologyConfig(name="neg_080_dwell_128", bad_marker_p_bad=0.80, cue_reliability=1.0, dwell_ticks=128, uncertainty_mode="spatial"),
        EcologyConfig(name="neg_080_static", bad_marker_p_bad=0.80, cue_reliability=1.0, dwell_ticks=None, uncertainty_mode="spatial"),
        # Spatial vs temporal uncertainty (at negative return p_bad=0.80)
        EcologyConfig(name="neg_080_temporal", bad_marker_p_bad=0.80, cue_reliability=1.0, dwell_ticks=64, uncertainty_mode="temporal"),
        EcologyConfig(name="neg_080_mixed", bad_marker_p_bad=0.80, cue_reliability=1.0, dwell_ticks=64, uncertainty_mode="mixed"),
        # Controller charge stress check (at negative return p_bad=0.80)
        EcologyConfig(name="neg_080_charged", bad_marker_p_bad=0.80, cue_reliability=1.0, dwell_ticks=64, uncertainty_mode="spatial", controller_charge_prob=0.25),
    ]


def evaluate_regime(
    cfg: EcologyConfig,
    seeds: tuple[int, ...] = tuple(910000011 + 1009 * i for i in range(8)),
    strategies: tuple[str, ...] = ALL_STRATEGIES,
) -> dict[str, Any]:
    """Run all strategies across paired seeds and summarize separately by outcome."""
    per_strategy: dict[str, list[dict[str, Any]]] = {s: [] for s in strategies}
    for s in strategies:
        for seed in seeds:
            per_strategy[s].append(simulate_world(cfg, s, seed))

    summary: dict[str, dict[str, Any]] = {}
    for s, rows in per_strategy.items():
        same_corrs = [r["spatial_same_patch_corr"] for r in rows if r["spatial_same_patch_corr"] is not None]
        diff_corrs = [r["spatial_diff_patch_corr"] for r in rows if r["spatial_diff_patch_corr"] is not None]
        ages = [r["mean_age_at_death"] for r in rows if r["mean_age_at_death"] is not None]
        summary[s] = dict(
            n=len(rows),
            diagnostic_reference_only=(s == "adaptive"),
            # Outcome 1: Survival (reported separately)
            survival_rate=float(np.mean([r["survived"] for r in rows])),
            mean_final_alive=float(np.mean([r["final_alive"] for r in rows])),
            mean_final_alive_fraction=float(np.mean([r["final_alive"] / cfg.capacity for r in rows])),
            mean_density=float(np.mean([r["mean_density"] for r in rows])),
            capacity_hit_fraction=float(np.mean([r["capacity_hit_fraction"] for r in rows])),
            # Outcome 2: Births (reported separately)
            mean_births=float(np.mean([r["births"] for r in rows])),
            mean_breeders=float(np.mean([r["breeders"] for r in rows])),
            # Outcome 3: Resource efficiency (reported separately)
            mean_good_gather_rate=float(np.mean([r["good_gather_rate"] for r in rows])),
            mean_realized_bad_rate=float(np.mean([r["realized_bad_rate"] for r in rows])),
            mean_net_intake_per_gather=float(np.mean([r["net_intake_per_gather"] for r in rows])),
            mean_net_energy_per_decision=float(np.mean([r["net_energy_per_decision"] for r in rows])),
            # Realized exposure diagnostics
            realized_bad_on_bad_marker=float(np.mean([r["realized_bad_on_bad_marker"] for r in rows])),
            realized_uptake=float(np.mean([r["realized_uptake"] for r in rows])),
            depletion_rate=float(np.mean([r["depletion_rate"] for r in rows])),
            repeat_visit_rate=float(np.mean([r["repeat_visit_rate"] for r in rows])),
            spatial_same_patch_corr=float(np.mean(same_corrs)) if same_corrs else None,
            spatial_diff_patch_corr=float(np.mean(diff_corrs)) if diff_corrs else None,
            mean_move_cost=float(np.mean([r["total_move_cost"] for r in rows])),
            mean_charge_cost=float(np.mean([r["total_charge_cost"] for r in rows])),
            mean_age_at_death=float(np.mean(ages)) if ages else None,
            mean_health=float(np.mean([r["mean_health"] for r in rows])),
            within_lifetime_both_markers=float(np.mean([r["within_lifetime_both_markers"] for r in rows])),
            within_lifetime_both_signs=float(np.mean([r["within_lifetime_both_signs"] for r in rows])),
            within_lifetime_multi_polarity=float(np.mean([r["within_lifetime_multi_polarity"] for r in rows])),
        )

    non_learning = [s for s in NON_LEARNING_STRATEGIES if s in summary]
    strongest = {}
    for metric in (
        "survival_rate",
        "mean_final_alive_fraction",
        "mean_births",
        "mean_good_gather_rate",
        "mean_net_energy_per_decision",
    ):
        best_s = max(non_learning, key=lambda s: summary[s][metric])
        strongest[metric] = dict(strategy=best_s, value=summary[best_s][metric])

    target_check = {}
    if "adaptive" in summary:
        ad = summary["adaptive"]
        surv_gap = ad["survival_rate"] - strongest["survival_rate"]["value"]
        pers_gap = ad["mean_final_alive_fraction"] - strongest["mean_final_alive_fraction"]["value"]
        good_gap = ad["mean_good_gather_rate"] - strongest["mean_good_gather_rate"]["value"]
        birth_gap = ad["mean_births"] - strongest["mean_births"]["value"]
        eff_gap = ad["mean_net_energy_per_decision"] - strongest["mean_net_energy_per_decision"]["value"]
        target_check = dict(
            provisional_target_pp=PROVISIONAL_TARGET_PP,
            survival_gap_vs_strongest=surv_gap,
            survival_clears_10pp=bool(surv_gap >= PROVISIONAL_TARGET_PP),
            persistence_gap_vs_strongest=pers_gap,
            persistence_clears_10pp=bool(pers_gap >= PROVISIONAL_TARGET_PP),
            good_gather_rate_gap_vs_strongest=good_gap,
            good_gather_rate_clears_10pp=bool(good_gap >= PROVISIONAL_TARGET_PP),
            births_gap_vs_strongest=birth_gap,
            net_energy_per_decision_gap_vs_strongest=eff_gap,
        )

    return dict(
        config=asdict(cfg),
        simplified=cfg.simplified_stats(),
        seeds=list(seeds),
        strategies=summary,
        strongest_non_learning=strongest,
        target_check=target_check,
    )


def run_suite(
    regimes: list[EcologyConfig] | None = None,
    seeds: tuple[int, ...] = tuple(910000011 + 1009 * i for i in range(8)),
) -> dict[str, Any]:
    chosen = regimes if regimes is not None else default_regimes()
    results = [evaluate_regime(cfg, seeds=seeds) for cfg in chosen]
    payload = dict(
        schema=SCHEMA,
        execution_authority=False,
        note=(
            "adaptive is diagnostic_reference_only; births, survival, and resource "
            "efficiency are reported separately and never collapsed into one scalar."
        ),
        d4_frozen_design=d4_frozen_design_stats(),
        regimes=results,
    )
    payload["sha256"] = _canonical_sha256(payload)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--origins", type=int, default=8)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()
    seeds = tuple(910000011 + 1009 * i for i in range(args.origins))
    report = run_suite(seeds=seeds)
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    else:
        print(text)


if __name__ == "__main__":
    main()
