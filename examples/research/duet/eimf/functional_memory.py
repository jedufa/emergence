"""EIMF Step 4: Functional memory investigation on evolved <=6-row organisms.

Explicitly separates:
1. ``state_influences_behavior``: changing internal hidden state or earlier
   native energy history changes the agent's chosen action.
2. ``functional_memory``: retaining information about past foraging experience
   and using it in **beneficial** decisions (higher net energy, fewer spoiled
   gathers, or better survival than reset, replaced, or scrambled memory).

Strictly enforces:
- ``<= 6`` computational rows (zero external lookup tables, zero hidden layers).
- **Native end-of-tick energy inputs ONLY** (``input_mode="native_energy"``,
  zero external ``cue*obs_fb``, unchanged native ``features[0..15]``).
- Exact W32 Philox4x32-10 RNG, exact ``__dp4a`` 7-action readout with reservoir
  tie-breaking, and exact W32 energy/uptake/move/rest/spoilage economics inside
  isolated disposable and living ``32x32`` toroidal copies.
- Evaluates evolved ``self_connections=True`` descendants across surviving,
  ordinary, low-ranked, and extinct strata (plus random protected origins) AND
  evolved ``self_connections=False`` controls.
- Separates deterministic ``scientific_sha256`` (aliased as ``sha256``) from
  ``execution_metadata`` and ``execution_metadata_sha256``.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from random import Random
import time
from typing import Any

from . import selfloop_history as sh
from . import yield_bounds
from .records import digest, load, require, seal

SCHEMA = "eimf.functional-memory.v1"
MAX_ROWS = sh.MAX_ROWS
WORLD_WIDTH = 32
SITES = WORLD_WIDTH * WORLD_WIDTH
ACTIONS = 7
FEATURES = 16
MASK32 = 0xFFFFFFFF

CLASSIFICATIONS = (
    "beneficial_functional_memory",
    "neutral_state_effect",
    "harmful_state_effect",
    "no_state_effect",
)
VERDICTS = ("demonstrated", "observed", "unresolved", "falsified")

# Default campaign-matched W32 ecology parameters
DEFAULT_ECO: dict[str, int | float] = {
    "p_bad": 0.55,
    "uptake_base": 8,
    "movement_cost": 1,
    "carrying_base": 80,
    "carrying_variation": 15,
    "growth_base": 4,
    "growth_variation": 2,
    "controller_cost": 1,
    "dwell_lo": 16,
    "dwell_hi": 32,
    "blank_prob": 0.08,
    "lifespan": 384,
}


# ---------------------------------------------------------------------------
# Exact W32 Philox4x32-10 RNG & native 16-feature controller_action
# ---------------------------------------------------------------------------

def _rotl32(x: int, k: int) -> int:
    x &= MASK32
    return ((x << k) | (x >> (32 - k))) & MASK32


def _rng_address_counter(domain: int, subject: int, operation: int, draw: int) -> tuple[int, int, int, int]:
    d_lo, d_hi = domain & MASK32, (domain >> 32) & MASK32
    s_lo, s_hi = subject & MASK32, (subject >> 32) & MASK32
    o_lo, o_hi = operation & MASK32, (operation >> 32) & MASK32
    w_lo, w_hi = draw & MASK32, (draw >> 32) & MASK32
    return (
        (s_lo ^ _rotl32(d_hi, 5) ^ _rotl32(o_lo, 17) ^ _rotl32(w_hi, 27)) & MASK32,
        (s_hi ^ _rotl32(d_lo, 7) ^ _rotl32(o_hi, 19) ^ _rotl32(w_lo, 29)) & MASK32,
        (d_lo ^ _rotl32(s_hi, 11) ^ _rotl32(o_lo, 23) ^ _rotl32(w_hi, 3)) & MASK32,
        (d_hi ^ _rotl32(s_lo, 13) ^ _rotl32(o_hi, 25) ^ _rotl32(w_lo, 5)) & MASK32,
    )


def philox4x32_10(counter: tuple[int, int, int, int], key: tuple[int, int]) -> tuple[int, int, int, int]:
    c0, c1, c2, c3 = counter
    k0, k1 = key[0] & MASK32, key[1] & MASK32
    for _ in range(10):
        p0 = 0xD2511F53 * c0
        p1 = 0xCD9E8D57 * c2
        lo0, hi0 = p0 & MASK32, (p0 >> 32) & MASK32
        lo1, hi1 = p1 & MASK32, (p1 >> 32) & MASK32
        c0 = (hi1 ^ c1 ^ k0) & MASK32
        c1 = lo1
        c2 = (hi0 ^ c3 ^ k1) & MASK32
        c3 = lo0
        k0 = (k0 + 0x9E3779B9) & MASK32
        k1 = (k1 + 0xBB67AE85) & MASK32
    return (c0, c1, c2, c3)


def counter_rng32(key: tuple[int, int], domain: int, subject: int, operation: int, draw: int) -> int:
    b0, b1, b2, b3 = philox4x32_10(_rng_address_counter(domain, subject, operation, draw), key)
    return (b0 ^ b1 ^ b2 ^ b3) & MASK32


def _clamp_i8(v: int) -> int:
    return max(-128, min(127, int(v)))


def _clamp_i16(v: int) -> int:
    return max(-32768, min(32767, int(v)))


def _trunc_div(num: int, den: int) -> int:
    """C++ truncation-toward-zero integer division for positive ``den``."""
    return int(num / den)


def movement_target(site: int, action: int) -> int:
    x = site & (WORLD_WIDTH - 1)
    y = site >> 5
    if action == 1:
        return ((y + WORLD_WIDTH - 1) & (WORLD_WIDTH - 1)) * WORLD_WIDTH + x
    if action == 2:
        return y * WORLD_WIDTH + ((x + 1) & (WORLD_WIDTH - 1))
    if action == 3:
        return ((y + 1) & (WORLD_WIDTH - 1)) * WORLD_WIDTH + x
    if action == 4:
        return y * WORLD_WIDTH + ((x + WORLD_WIDTH - 1) & (WORLD_WIDTH - 1))
    return site


def native_features(
    *,
    energy: int,
    health: int,
    age: int,
    site: int,
    resource: int,
    scent: int,
    waste: int,
    wdl: int = 0,
    jungle: int = 0,
    impact: int = 0,
    pending: int = 0,
    terrain: int = 0,
    north_empty: bool = True,
    east_empty: bool = True,
    uid: int = 1,
    tick: int = 0,
) -> list[int]:
    """Exact mirror of native W32 ``features[0..15]`` with unchanged ``features[8]``."""
    return [
        32,
        _clamp_i8(_trunc_div(energy, 8) - 16),
        _clamp_i8(_trunc_div(health, 4) - 16),
        _clamp_i8(_trunc_div(resource, 4) - 16),
        _clamp_i8(wdl * 8 - 16),
        _clamp_i8(jungle - 16),
        _clamp_i8(_trunc_div(impact, 4) - 16),
        _clamp_i8(_trunc_div(pending, 4) - 16),
        _clamp_i8(_trunc_div(scent, 4) - 16),
        _clamp_i8(_trunc_div(waste, 4) - 16),
        _clamp_i8(_trunc_div(age, 8) - 16),
        16 if north_empty else -16,
        16 if east_empty else -16,
        16 if (uid & 1) else -16,
        16 if (tick & 1) else -16,
        _clamp_i8(resource - impact - terrain * 8),
    ]


def controller_action(
    policy_weights: list[int],
    features: list[int],
    sixrow_offsets: list[int],
    *,
    tick_key: tuple[int, int],
    uid: int,
    random_ties: bool = True,
) -> tuple[int, list[int]]:
    """Exact mirror of W32 ``controller_action`` with ``sixrow_offsets`` and Philox ties."""
    require(len(policy_weights) == ACTIONS * FEATURES, "expected 112 native policy weights")
    require(len(features) == FEATURES and len(sixrow_offsets) == ACTIONS, "invalid feature/offset length")
    scores = [0] * ACTIONS
    ties = 0
    selected = 0
    selected_score = -(1 << 31)
    for action in range(ACTIONS):
        base = action * FEATURES
        score = sum(int(policy_weights[base + f]) * int(features[f]) for f in range(FEATURES))
        score += int(sixrow_offsets[action])
        scores[action] = score
        if score > selected_score:
            selected_score = score
            selected = action
            ties = 1
        elif score == selected_score and random_ties:
            ties += 1
            draw = counter_rng32(tick_key, 0x71CD29, uid, action, 0)
            if ((draw * ties) >> 32) == 0:
                selected = action
    return selected, scores


# ---------------------------------------------------------------------------
# Isolated W32-equivalent single-agent toroidal ecology
# ---------------------------------------------------------------------------

def _patch_id(site: int) -> int:
    return (site // 64) * 16 + (site % 32) // 2


def _site_bad(field_seed: int, site: int, polarity: int, p_bad: float) -> bool:
    eff_rank = counter_rng32((field_seed, 1), 0xD4000001, _patch_id(site), 0, 0) & 1023
    bad_ranks = int(round(p_bad * 512.0))
    if polarity > 0:
        return eff_rank < 512 and eff_rank < bad_ranks
    return eff_rank >= 512 and (1023 - eff_rank) < bad_ranks


def _build_polarity_schedule(schedule_seed: int, total_ticks: int, eco: dict[str, int | float]) -> list[int]:
    dlo = int(eco["dwell_lo"])
    dhi = int(eco["dwell_hi"])
    span = dhi - dlo + 1
    pol = 1 if (counter_rng32((schedule_seed, 2), 0x51A10400, 0, 0, 0) & 1) else -1
    next_sw = 1 + ((counter_rng32((schedule_seed, 2), 0x51A10402, 0, 0, 0) * dhi) >> 32)
    dwell_idx = 1
    out: list[int] = []
    for t in range(total_ticks):
        if t > 0 and t == next_sw:
            pol = -pol
            step = dlo + ((counter_rng32((schedule_seed, 2), 0x51A10402, dwell_idx, 0, 0) * span) >> 32)
            dwell_idx += 1
            next_sw = t + step
        out.append(pol)
    return out


def _initial_env(field_seed: int, eco: dict[str, int | float]) -> dict[str, Any]:
    carry_base = int(eco["carrying_base"])
    carry_var = int(eco["carrying_variation"])
    grow_base = int(eco["growth_base"])
    grow_var = int(eco["growth_variation"])
    caps = [
        carry_base + (counter_rng32((field_seed, 3), 0x9E001, s, 0, 0) % (carry_var + 1))
        for s in range(SITES)
    ]
    grows = [
        grow_base + (counter_rng32((field_seed, 3), 0x9E002, s, 0, 0) % (grow_var + 1))
        for s in range(SITES)
    ]
    res = list(caps)
    scent = [0] * SITES
    waste = [0] * SITES
    return {"caps": caps, "grows": grows, "res": res, "scent": scent, "waste": waste}


def _clone_env(env: dict[str, Any]) -> dict[str, Any]:
    return {
        "caps": env["caps"],  # immutable
        "grows": env["grows"],  # immutable
        "res": list(env["res"]),
        "scent": list(env["scent"]),
        "waste": list(env["waste"]),
    }


def _replay_from_history(circuit: dict[str, Any], energy_history: list[int]) -> list[int]:
    h = [0] * circuit["rows"]
    for x in energy_history:
        h = sh.apply_sixrow_net(circuit, h, x)
    return h


def _step_energy_delta(
    action: int,
    resource: int,
    bad: bool,
    eco: dict[str, int | float],
    *,
    paid_cost: int,
) -> tuple[int, int, str]:
    """Return ``(energy_delta, uptake_taken, outcome_kind)`` matching W32."""
    delta = -1 - paid_cost
    uptake_taken = 0
    outcome = "other"
    if 1 <= action <= 4:
        delta -= int(eco["movement_cost"])
        outcome = "move"
    elif action == 0:
        delta += 1
        outcome = "rest"
    elif action == 5:
        if resource > 0:
            uptake_taken = min(resource, int(eco["uptake_base"]))
            if bad:
                delta -= uptake_taken
                outcome = "bad_gather"
            else:
                delta += uptake_taken
                outcome = "good_gather"
        else:
            outcome = "empty_gather"
    return delta, uptake_taken, outcome


def _env_regrow_visited(env: dict[str, Any], visited: set[int]) -> None:
    res = env["res"]
    caps = env["caps"]
    grows = env["grows"]
    for s in visited:
        if res[s] < caps[s]:
            res[s] = min(caps[s], res[s] + grows[s])


def _run_episode_segment(
    *,
    circuit: dict[str, Any],
    policy: list[int],
    env: dict[str, Any],
    phys: dict[str, int],
    h: list[int],
    pol_schedule: list[int],
    field_seed: int,
    start_tick: int,
    ticks: int,
    eco: dict[str, int | float],
    clamp_zero: bool = False,
    shuffled_spoilage: bool = False,
    visited: set[int] | None = None,
) -> dict[str, Any]:
    """Advance an isolated W32-equivalent single agent copy for ``ticks``."""
    history: list[int] = []
    visited_sites = set() if visited is None else visited
    energy = phys["energy"]
    health = phys["health"]
    age = phys["age"]
    site = phys["site"]
    uid = phys["uid"]
    lifespan = int(eco["lifespan"])
    p_bad = float(eco["p_bad"])
    ctrl_cost = int(eco["controller_cost"])
    use_ctrl_cost = circuit["self_connections"] or any(circuit["out"][i][a] != 0 for i in range(circuit["rows"]) for a in range(ACTIONS))
    paid_flag = 1 if (use_ctrl_cost and ctrl_cost > 0 and (counter_rng32((field_seed, 7), 0x71D2C0, uid, 0, 0) & 127) < ctrl_cost) else 0

    good_g = 0
    bad_g = 0
    empty_g = 0
    rests = 0
    moves = 0
    gathers = 0
    actions_seq: list[int] = []
    alive = True
    ticks_survived = 0
    start_energy = energy

    for offset in range(ticks):
        if not alive:
            break
        tick = start_tick + offset
        tick_key = (field_seed ^ 0xA5A5, tick + 1)
        if shuffled_spoilage:
            bad = bool((counter_rng32((field_seed, 9), 0xBAADF00D, site, tick, uid) % 1000) < int(round(p_bad * 1000)))
        else:
            bad = _site_bad(field_seed, site, pol_schedule[tick], p_bad)

        cur_h = [0] * circuit["rows"] if clamp_zero else h
        offsets = sh.score_sixrow_offsets(circuit, cur_h)
        feats = native_features(
            energy=energy,
            health=health,
            age=age,
            site=site,
            resource=env["res"][site],
            scent=env["scent"][site],
            waste=env["waste"][site],
            uid=uid,
            tick=tick,
        )
        action, _scores = controller_action(policy, feats, offsets, tick_key=tick_key, uid=uid)
        actions_seq.append(action)

        # W32 movement executes before effects.
        target_site = movement_target(site, action) if 1 <= action <= 4 else site
        env["scent"][target_site] = min(4095, env["scent"][target_site] + 2)
        env["waste"][target_site] = min(4095, env["waste"][target_site] + 1)
        visited_sites.add(target_site)
        d_e, taken, kind = _step_energy_delta(
            action, env["res"][target_site], bad if target_site == site else (
                bool((counter_rng32((field_seed, 9), 0xBAADF00D, target_site, tick, uid) % 1000) < int(round(p_bad * 1000)))
                if shuffled_spoilage else _site_bad(field_seed, target_site, pol_schedule[tick], p_bad)
            ),
            eco, paid_cost=paid_flag,
        )
        if kind == "good_gather":
            good_g += 1
            gathers += 1
            env["res"][target_site] -= taken
            env["waste"][target_site] = min(4095, env["waste"][target_site] + taken)
        elif kind == "bad_gather":
            bad_g += 1
            gathers += 1
            env["res"][target_site] -= taken
            env["waste"][target_site] = min(4095, env["waste"][target_site] + taken)
        elif kind == "empty_gather":
            empty_g += 1
            gathers += 1
        elif kind == "rest":
            rests += 1
        elif kind == "move":
            moves += 1

        site = target_site
        energy = _clamp_i16(energy + d_e)
        age += 1
        ticks_survived += 1

        if energy <= 0 or health <= 0 or age > lifespan:
            alive = False
        else:
            # Native end-of-tick energy input (remember)
            history.append(energy)
            if not clamp_zero:
                h = sh.apply_sixrow_net(circuit, h, energy)
        _env_regrow_visited(env, visited_sites)

    denom = good_g + bad_g
    return {
        "phys": {"energy": energy, "health": health, "age": age, "site": site, "uid": uid},
        "h": h,
        "history": history,
        "visited": visited_sites,
        "alive": alive,
        "ticks_survived": ticks_survived,
        "final_energy": energy,
        "net_energy": energy - start_energy,
        "gathers": gathers,
        "good_gathers": good_g,
        "bad_gathers": bad_g,
        "empty_gathers": empty_g,
        "spoiled_gather_rate": (bad_g / denom) if denom > 0 else 0.0,
        "rests": rests,
        "moves": moves,
        "actions": actions_seq,
    }


def _evaluate_disposable_and_living(
    record: dict[str, Any],
    *,
    episodes: int,
    warmup_ticks: int,
    living_horizon: int,
    base_seed: int,
    eco: dict[str, int | float],
    include_negative_control: bool = True,
) -> dict[str, Any]:
    """Run (a) disposable 1-tick counterfactuals and (b) living multi-tick forks."""
    circuit = sh.express_sixrow_circuit(record["sixrow_weights"])
    policy = [int(v) for v in record["native_policy_weights"]]
    if len(policy) != ACTIONS * FEATURES:
        policy = [0] * (ACTIONS * FEATURES)
    rows = circuit["rows"]

    disposable_arms = ("lag7_substitution", "lag3_substitution", "hidden_state_reset", "scrambled_earlier_history")
    disp_stats = {
        arm: {
            "probes": 0,
            "hidden_deltas": 0,
            "score_deltas": 0,
            "action_deltas": 0,
            "payoff_deltas": [],
            "spoilage_avoid_deltas": [],
        }
        for arm in disposable_arms
    }
    neg_ctrl_payoff: list[float] = []
    neg_ctrl_action_deltas = 0
    neg_ctrl_probes = 0

    living_arms = (
        "reset_hidden_state",
        "older_history_replaced",
        "scrambled_history",
        "recent_2_only",
        "persistent_zero_ablation",
    )
    living_stats = {
        arm: {
            "net_energy_deltas": [],
            "spoiled_deltas": [],  # arm - intact (positive => intact had fewer spoiled gathers)
            "survival_deltas": [],  # intact_alive - arm_alive
            "ticks_deltas": [],
            "action_div_rates": [],
        }
        for arm in living_arms
    }
    intact_living_net_e: list[float] = []
    intact_living_spoil: list[float] = []
    intact_living_surv = 0
    living_episodes_run = 0

    def _run_condition(shuffled: bool) -> None:
        nonlocal intact_living_surv, living_episodes_run, neg_ctrl_action_deltas, neg_ctrl_probes
        for ep in range(episodes):
            field_seed = base_seed + ep * 1009 + (record["origin"] % 997)
            sched_seed = base_seed + 500_000 + ep * 977 + (record["uid"] % 991)
            total_ticks = warmup_ticks + living_horizon + 2
            pol_sched = _build_polarity_schedule(sched_seed, total_ticks, eco)
            env = _initial_env(field_seed, eco)
            start_site = counter_rng32((field_seed, 5), 0x1234, ep, record["uid"], 0) % SITES
            init_phys = {
                "energy": 96,
                "health": 80,
                "age": 0,
                "site": start_site,
                "uid": max(1, int(record["uid"])),
            }
            warm = _run_episode_segment(
                circuit=circuit,
                policy=policy,
                env=env,
                phys=init_phys,
                h=[0] * rows,
                pol_schedule=pol_sched,
                field_seed=field_seed,
                start_tick=0,
                ticks=warmup_ticks,
                eco=eco,
                shuffled_spoilage=shuffled,
            )
            if not warm["alive"] or len(warm["history"]) < 10:
                continue

            hist = warm["history"]
            h_fact = warm["h"]
            phys_fork = dict(warm["phys"])
            site = phys_fork["site"]
            res_here = env["res"][site]
            bad_now = (
                bool((counter_rng32((field_seed, 9), 0xBAADF00D, site, warmup_ticks, phys_fork["uid"]) % 1000) < int(round(float(eco["p_bad"]) * 1000)))
                if shuffled else _site_bad(field_seed, site, pol_sched[warmup_ticks], float(eco["p_bad"]))
            )
            feats = native_features(
                energy=phys_fork["energy"],
                health=phys_fork["health"],
                age=phys_fork["age"],
                site=site,
                resource=res_here,
                scent=env["scent"][site],
                waste=env["waste"][site],
                uid=phys_fork["uid"],
                tick=warmup_ticks,
            )
            tick_key = (field_seed ^ 0xA5A5, warmup_ticks + 1)
            ctrl_cost = int(eco["controller_cost"])
            use_ctrl_cost = circuit["self_connections"] or any(circuit["out"][i][a] != 0 for i in range(rows) for a in range(ACTIONS))
            paid_flag = 1 if (use_ctrl_cost and ctrl_cost > 0 and (counter_rng32((field_seed, 7), 0x71D2C0, phys_fork["uid"], 0, 0) & 127) < ctrl_cost) else 0

            off_fact = sh.score_sixrow_offsets(circuit, h_fact)
            act_fact, _ = controller_action(policy, feats, off_fact, tick_key=tick_key, uid=phys_fork["uid"])
            e_fact, _tk, kind_fact = _step_energy_delta(act_fact, res_here, bad_now, eco, paid_cost=paid_flag)
            sp_fact = 1.0 if kind_fact == "bad_gather" else 0.0

            # Build strictly matched older-history perturbations (recent ticks & current physiology identical!)
            hist_lag7 = list(hist)
            hist_lag7[-7] = hist[-6] if hist[-6] != hist[-7] else (hist[-7] + 16)
            h_lag7 = _replay_from_history(circuit, hist_lag7)

            hist_lag3 = list(hist)
            hist_lag3[-3] = hist[-2] if hist[-2] != hist[-3] else (hist[-3] + 16)
            h_lag3 = _replay_from_history(circuit, hist_lag3)

            h_reset = [0] * rows

            prefix = list(hist[:-2])
            suffix = list(hist[-2:])
            rng_scr = Random(field_seed ^ (ep * 131 + 17))
            rng_scr.shuffle(prefix)
            hist_scrambled = prefix + suffix
            h_scrambled = _replay_from_history(circuit, hist_scrambled)

            # Unbiased older-history replacement: flatten earlier prefix to its exact integer mean
            # (zero adversarial alternating +/-480 injection), holding recent 2 ticks identical!
            older_mean = int(round(sum(hist[:-2]) / len(hist[:-2])))
            hist_older_rep = [older_mean] * (len(hist) - 2) + list(hist[-2:])
            h_older_rep = _replay_from_history(circuit, hist_older_rep)

            # Isolate >2-tick retained history from <=2-tick immediate energy-difference feedback.
            h_recent2 = _replay_from_history(circuit, list(hist[-2:]))

            # (a) Controlled disposable-state counterfactuals
            pert_map = {
                "lag7_substitution": h_lag7,
                "lag3_substitution": h_lag3,
                "hidden_state_reset": h_reset,
                "scrambled_earlier_history": h_scrambled,
            }
            if shuffled:
                off_alt = sh.score_sixrow_offsets(circuit, h_scrambled)
                act_alt, _ = controller_action(policy, feats, off_alt, tick_key=tick_key, uid=phys_fork["uid"])
                e_alt, _tk, _kind = _step_energy_delta(act_alt, res_here, bad_now, eco, paid_cost=paid_flag)
                neg_ctrl_probes += 1
                if act_alt != act_fact:
                    neg_ctrl_action_deltas += 1
                neg_ctrl_payoff.append(float(e_fact - e_alt))
                continue

            for arm, h_alt in pert_map.items():
                off_alt = sh.score_sixrow_offsets(circuit, h_alt)
                act_alt, _ = controller_action(policy, feats, off_alt, tick_key=tick_key, uid=phys_fork["uid"])
                e_alt, _tk, kind_alt = _step_energy_delta(act_alt, res_here, bad_now, eco, paid_cost=paid_flag)
                sp_alt = 1.0 if kind_alt == "bad_gather" else 0.0
                st = disp_stats[arm]
                st["probes"] += 1
                if h_alt != h_fact:
                    st["hidden_deltas"] += 1
                if off_alt != off_fact:
                    st["score_deltas"] += 1
                if act_alt != act_fact:
                    st["action_deltas"] += 1
                st["payoff_deltas"].append(float(e_fact - e_alt))
                st["spoilage_avoid_deltas"].append(sp_alt - sp_fact)

            # (b) Living multi-tick counterfactual continuation from identical physical fork state
            living_episodes_run += 1
            intact = _run_episode_segment(
                circuit=circuit,
                policy=policy,
                env=_clone_env(env),
                phys=dict(phys_fork),
                h=list(h_fact),
                pol_schedule=pol_sched,
                field_seed=field_seed,
                start_tick=warmup_ticks,
                ticks=living_horizon,
                eco=eco,
                visited=set(warm["visited"]),
            )
            intact_living_net_e.append(float(intact["net_energy"]))
            intact_living_spoil.append(float(intact["spoiled_gather_rate"]))
            if intact["alive"]:
                intact_living_surv += 1

            fork_specs = (
                ("reset_hidden_state", h_reset, False),
                ("older_history_replaced", h_older_rep, False),
                ("scrambled_history", h_scrambled, False),
                ("recent_2_only", h_recent2, False),
                ("persistent_zero_ablation", h_reset, True),
            )
            for arm, h0_arm, clamp_z in fork_specs:
                alt_run = _run_episode_segment(
                    circuit=circuit,
                    policy=policy,
                    env=_clone_env(env),
                    phys=dict(phys_fork),
                    h=list(h0_arm),
                    pol_schedule=pol_sched,
                    field_seed=field_seed,
                    start_tick=warmup_ticks,
                    ticks=living_horizon,
                    eco=eco,
                    clamp_zero=clamp_z,
                    visited=set(warm["visited"]),
                )
                n_cmp = min(len(intact["actions"]), len(alt_run["actions"]))
                div_rate = (
                    sum(1 for a, b in zip(intact["actions"][:n_cmp], alt_run["actions"][:n_cmp]) if a != b) / n_cmp
                    if n_cmp > 0 else 0.0
                )
                ls = living_stats[arm]
                ls["net_energy_deltas"].append(float(intact["net_energy"] - alt_run["net_energy"]))
                ls["spoiled_deltas"].append(float(alt_run["spoiled_gather_rate"] - intact["spoiled_gather_rate"]))
                ls["survival_deltas"].append(float(int(intact["alive"]) - int(alt_run["alive"])))
                ls["ticks_deltas"].append(float(intact["ticks_survived"] - alt_run["ticks_survived"]))
                ls["action_div_rates"].append(div_rate)

    _run_condition(shuffled=False)
    if include_negative_control:
        _run_condition(shuffled=True)

    # Summarize disposable counterfactuals
    disp_summary: dict[str, Any] = {}
    any_action_change = False
    for arm, st in disp_stats.items():
        n = st["probes"]
        if st["action_deltas"] > 0:
            any_action_change = True
        disp_summary[arm] = {
            "probes": n,
            "hidden_deltas": st["hidden_deltas"],
            "hidden_delta_rate": (st["hidden_deltas"] / n) if n else 0.0,
            "score_deltas": st["score_deltas"],
            "score_delta_rate": (st["score_deltas"] / n) if n else 0.0,
            "action_deltas": st["action_deltas"],
            "action_change_rate": (st["action_deltas"] / n) if n else 0.0,
            "action_change_cp_bounds": yield_bounds.interval(st["action_deltas"], n) if n else None,
            "immediate_1tick_energy_payoff_delta": sh.paired_summary(st["payoff_deltas"], seed=base_seed + 11),
            "spoiled_gather_avoidance_delta": sh.paired_summary(st["spoilage_avoid_deltas"], seed=base_seed + 13),
        }

    # Summarize living multi-tick continuations
    living_summary: dict[str, Any] = {}
    for arm, ls in living_stats.items():
        if any(r > 0.0 for r in ls["action_div_rates"]):
            any_action_change = True
        living_summary[arm] = {
            "episodes": len(ls["net_energy_deltas"]),
            "action_divergence_mean": (
                sum(ls["action_div_rates"]) / len(ls["action_div_rates"])
                if ls["action_div_rates"] else 0.0
            ),
            "net_energy_delta": sh.paired_summary(ls["net_energy_deltas"], seed=base_seed + 21),
            "spoiled_gather_avoidance_delta": sh.paired_summary(ls["spoiled_deltas"], seed=base_seed + 23),
            "survival_delta": sh.paired_summary(ls["survival_deltas"], seed=base_seed + 25),
            "ticks_survived_delta": sh.paired_summary(ls["ticks_deltas"], seed=base_seed + 27),
        }

    # Honest per-organism classification strictly distinguishing state-effect vs beneficial functional memory.
    classification = classify_organism_memory(
        any_action_change=any_action_change,
        living_summary=living_summary,
    )
    motif = sh.classify_motif(circuit)
    return {
        "origin": record["origin"],
        "uid": record["uid"],
        "tick": record["tick"],
        "self_connections": record["self_connections"],
        "stratum": record.get("resolved_stratum") or record["stratum_hint"] or ("extinct" if record["extinct"] else "ordinary"),
        "sample_stratum": record["stratum_hint"],
        "protected": record["protected"],
        "extinct": record["extinct"],
        "rows": rows,
        "diag": circuit["diag"],
        "motif": motif["motif"],
        "sign_profile": motif["sign_profile"],
        "state_influences_behavior": any_action_change,
        "classification": classification,
        "disposable_counterfactuals": disp_summary,
        "living_continuation": {
            "episodes": living_episodes_run,
            "horizon_ticks": living_horizon,
            "intact_mean_net_energy": (
                sum(intact_living_net_e) / len(intact_living_net_e) if intact_living_net_e else None
            ),
            "intact_mean_spoiled_rate": (
                sum(intact_living_spoil) / len(intact_living_spoil) if intact_living_spoil else None
            ),
            "intact_survived": intact_living_surv,
            "arms": living_summary,
        },
        "negative_control_shuffled_regime": {
            "probes": neg_ctrl_probes,
            "action_deltas": neg_ctrl_action_deltas,
            "payoff_delta": sh.paired_summary(neg_ctrl_payoff, seed=base_seed + 31),
        } if include_negative_control else None,
    }


def _arm_direction(info: dict[str, Any] | None) -> int:
    """Return +1 (intact better), -1 (intact worse), or 0 (inconclusive/empty)."""
    if not info or info["episodes"] == 0:
        return 0
    ne = info["net_energy_delta"]
    sp = info["spoiled_gather_avoidance_delta"]
    sv = info["survival_delta"]
    pos = any((x["ci95_low"] is not None and x["ci95_low"] > 0.0) for x in (ne, sp, sv))
    neg = any((x["ci95_high"] is not None and x["ci95_high"] < 0.0) for x in (ne, sp, sv))
    if pos and not neg:
        return 1
    if neg and not pos:
        return -1
    return 0


def classify_organism_memory(
    *,
    any_action_change: bool,
    living_summary: dict[str, Any],
) -> str:
    """Strictly separate action-change from beneficial functional memory.

    Requires ``reset_hidden_state`` (erasing retained state at the fork boundary)
    to be strictly worse than ``intact_memory`` AND at least one of
    ``(older_history_replaced, scrambled_history, recent_2_only)`` to agree with
    zero contradicting negative arms; adversarial-only or clamped-only gains do
    NOT qualify as retained functional memory.
    """
    if not any_action_change:
        return "no_state_effect"
    rst_dir = _arm_direction(living_summary.get("reset_hidden_state"))
    other_arms = ("older_history_replaced", "scrambled_history", "recent_2_only")
    other_dirs = [_arm_direction(living_summary.get(a)) for a in other_arms]
    all_dirs = [rst_dir, *other_dirs]
    if rst_dir == 1 and sum(1 for d in other_dirs if d == 1) >= 1 and all(d >= 0 for d in all_dirs):
        return "beneficial_functional_memory"
    if (rst_dir == -1 and sum(1 for d in other_dirs if d == -1) >= 1 and all(d <= 0 for d in all_dirs)) or sum(
        1 for d in all_dirs if d == -1
    ) >= 2 and all(d <= 0 for d in all_dirs):
        return "harmful_state_effect"
    return "neutral_state_effect"


def _resolve_stratum(d: dict[str, Any], world_strata: dict[int, str]) -> str:
    hint = d.get("stratum_hint")
    if hint in sh.STRATA:
        return hint
    return world_strata.get(d["origin"], "extinct" if d["extinct"] else "ordinary")


def _select_cohort(
    descendants: list[dict[str, Any]],
    *,
    world_strata: dict[int, str] | None = None,
    max_true_per_stratum: int = 8,
    max_false_controls: int = 12,
    protected_origins: set[int] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically sample diagonal-carrying True descendants + False controls."""
    prot = protected_origins or set()
    wstrata = world_strata or {}
    true_pool = [d for d in descendants if d["self_connections"]]
    false_pool = [d for d in descendants if not d["self_connections"]]

    # Prefer diagonal-carrying descendants for True arm while preserving strata & protected origins.
    chosen_true: list[dict[str, Any]] = []
    seen_true: set[tuple[int, int, int]] = set()
    for stratum in sh.STRATA:
        bucket = [
            d for d in true_pool
            if _resolve_stratum(d, wstrata) == stratum
            and any(v != 0 for v in sh.express_sixrow_circuit(d["sixrow_weights"])["diag"])
        ]
        bucket.sort(key=lambda d: (
            -int(d["protected"] or d["origin"] in prot),
            -d["tick"],
            digest(["fm-true", stratum, d["origin"], d["uid"], d["tick"]]),
        ))
        for d in bucket[:max_true_per_stratum]:
            key = (d["origin"], d["uid"], d["tick"])
            if key not in seen_true:
                seen_true.add(key)
                chosen_true.append({**d, "resolved_stratum": stratum})

    # Also include protected-origin True descendants not yet selected.
    prot_extra = [
        d for d in true_pool
        if (d["protected"] or d["origin"] in prot) and (d["origin"], d["uid"], d["tick"]) not in seen_true
    ]
    prot_extra.sort(key=lambda d: digest(["fm-prot", d["origin"], d["uid"], d["tick"]]))
    for d in prot_extra[:max_true_per_stratum]:
        seen_true.add((d["origin"], d["uid"], d["tick"]))
        chosen_true.append({**d, "resolved_stratum": _resolve_stratum(d, wstrata)})

    # Fallback if strata hints differed from standard names
    if not chosen_true and true_pool:
        fallback = sorted(true_pool, key=lambda d: digest(["fm-fb", d["origin"], d["uid"], d["tick"]]))
        chosen_true.extend({**d, "resolved_stratum": _resolve_stratum(d, wstrata)} for d in fallback[:max_true_per_stratum * 2])

    false_sorted = sorted(false_pool, key=lambda d: (-d["tick"], digest(["fm-false", d["origin"], d["uid"], d["tick"]])))
    chosen_false = [{**d, "resolved_stratum": _resolve_stratum(d, wstrata)} for d in false_sorted[:max_false_controls]]
    return chosen_true, chosen_false


def _cohort_summary(results: list[dict[str, Any]], label: str) -> dict[str, Any]:
    n = len(results)
    counts = Counter(r["classification"] for r in results)
    n_state = sum(1 for r in results if r["state_influences_behavior"])
    n_ben = counts["beneficial_functional_memory"]
    n_harm = counts["harmful_state_effect"]
    n_neut = counts["neutral_state_effect"]
    n_none = counts["no_state_effect"]

    by_stratum: dict[str, Counter[str]] = {}
    for r in results:
        by_stratum.setdefault(r["stratum"], Counter())[r["classification"]] += 1

    # Pool organism-level mean living net-energy & spoilage deltas across primary counterfactuals
    pooled_living: dict[str, Any] = {}
    for arm in ("reset_hidden_state", "older_history_replaced", "scrambled_history", "recent_2_only", "persistent_zero_ablation"):
        ne_means = [
            r["living_continuation"]["arms"][arm]["net_energy_delta"]["mean_delta"]
            for r in results
            if r["living_continuation"]["arms"][arm]["net_energy_delta"]["mean_delta"] is not None
        ]
        sp_means = [
            r["living_continuation"]["arms"][arm]["spoiled_gather_avoidance_delta"]["mean_delta"]
            for r in results
            if r["living_continuation"]["arms"][arm]["spoiled_gather_avoidance_delta"]["mean_delta"] is not None
        ]
        sv_means = [
            r["living_continuation"]["arms"][arm]["survival_delta"]["mean_delta"]
            for r in results
            if r["living_continuation"]["arms"][arm]["survival_delta"]["mean_delta"] is not None
        ]
        pooled_living[arm] = {
            "net_energy_delta_across_organisms": sh.paired_summary(ne_means, seed=701 + len(arm)),
            "spoiled_avoidance_delta_across_organisms": sh.paired_summary(sp_means, seed=711 + len(arm)),
            "survival_delta_across_organisms": sh.paired_summary(sv_means, seed=721 + len(arm)),
        }

    return {
        "cohort": label,
        "tested_organisms": n,
        "state_influences_behavior_count": n_state,
        "state_influences_behavior_cp_bounds": yield_bounds.interval(n_state, n) if n else None,
        "classifications": {k: counts[k] for k in CLASSIFICATIONS},
        "beneficial_cp_bounds": yield_bounds.interval(n_ben, n) if n else None,
        "harmful_cp_bounds": yield_bounds.interval(n_harm, n) if n else None,
        "neutral_cp_bounds": yield_bounds.interval(n_neut, n) if n else None,
        "no_state_effect_cp_bounds": yield_bounds.interval(n_none, n) if n else None,
        "by_stratum": {s: dict(sorted(c.items())) for s, c in sorted(by_stratum.items())},
        "pooled_living_continuation": pooled_living,
    }


def _determine_verdict(true_summary: dict[str, Any], false_summary: dict[str, Any]) -> dict[str, Any]:
    n = true_summary["tested_organisms"]
    n_ben = true_summary["classifications"]["beneficial_functional_memory"]
    n_harm = true_summary["classifications"]["harmful_state_effect"]
    n_state = true_summary["state_influences_behavior_count"]
    ben_lo = true_summary["beneficial_cp_bounds"]["interval"][0] if n else 0.0
    false_ben = false_summary["classifications"]["beneficial_functional_memory"]
    false_n = false_summary["tested_organisms"]
    false_ben_hi = false_summary["beneficial_cp_bounds"]["interval"][1] if false_n else 1.0

    # Check pooled living continuation benefit: reset_hidden_state is mandatory alongside
    # older_history_replaced / scrambled_history / recent_2_only so adversarial shifts or
    # clamped-zero activity loss alone cannot claim retained functional memory.
    r_ne = true_summary["pooled_living_continuation"]["reset_hidden_state"]["net_energy_delta_across_organisms"]
    s_ne = true_summary["pooled_living_continuation"]["scrambled_history"]["net_energy_delta_across_organisms"]
    o_ne = true_summary["pooled_living_continuation"]["older_history_replaced"]["net_energy_delta_across_organisms"]
    rc_ne = true_summary["pooled_living_continuation"]["recent_2_only"]["net_energy_delta_across_organisms"]
    rst_pos = (r_ne["ci95_low"] or 0.0) > 0.0
    rst_neg = (r_ne["ci95_high"] or 0.0) < 0.0
    pooled_pos = sum(1 for x in (r_ne, s_ne, o_ne, rc_ne) if (x["ci95_low"] or 0.0) > 0.0)
    pooled_neg = sum(1 for x in (r_ne, s_ne, o_ne, rc_ne) if (x["ci95_high"] or 0.0) < 0.0)

    if (
        n >= 8
        and n_ben >= 3
        and rst_pos
        and pooled_pos >= 2
        and pooled_neg == 0
        and (false_n == 0 or ben_lo > false_ben / max(1, false_n) or (n_ben / n) > false_ben_hi)
    ):
        verdict = "demonstrated"
        rationale = (
            "Multiple evolved self_connections=True organisms AND the cohort-level mean "
            "beat reset_hidden_state plus at least one unbiased older-history counterfactual "
            "(older_history_replaced, scrambled_history, or recent_2_only) with zero contradiction."
        )
    elif n_ben >= 1 and not rst_neg and pooled_neg == 0:
        verdict = "observed"
        rationale = (
            "Individual evolved self_connections=True organism(s) beat reset_hidden_state "
            "and >=1 unbiased older-history counterfactual, but cohort-level superiority over "
            "reset_hidden_state (separating >2-tick retention from ongoing state control) "
            "was not established."
        )
    elif n >= 8 and n_ben == 0 and (rst_neg and pooled_neg >= 2 or (n_harm > 0 and n_harm >= n_ben + 2)):
        verdict = "falsified"
        rationale = (
            "Tested diagonal-carrying cohort showed zero beneficial functional memory cases "
            "and systematic negative living energy deltas relative to reset and unbiased "
            "older-history counterfactuals."
        )
    elif n >= 8 and n_state == 0:
        verdict = "falsified"
        rationale = "State had zero effect on behavior across the tested cohort."
    else:
        verdict = "unresolved"
        rationale = (
            "Ongoing state strongly influenced behavior (cf. persistent_zero_ablation), yet "
            "retaining >2-tick state across fork boundaries did not consistently beat "
            "reset_hidden_state alongside unbiased older-history controls; functional memory "
            "retention remains unresolved cohort-wide."
        )
    return {
        "verdict": verdict,
        "state_influences_behavior_observed": n_state > 0,
        "reset_hidden_state_cohort_positive": rst_pos,
        "reset_hidden_state_cohort_negative": rst_neg,
        "beneficial_organisms_true": n_ben,
        "beneficial_organisms_false": false_ben,
        "harmful_organisms_true": n_harm,
        "pooled_positive_primary_arms": pooled_pos,
        "pooled_negative_primary_arms": pooled_neg,
        "rationale": rationale,
    }


def investigate_functional_memory(
    handoff: dict[str, Any],
    *,
    episodes: int = 16,
    warmup_ticks: int = 32,
    living_horizon: int = 128,
    max_true_per_stratum: int = 8,
    max_false_controls: int = 12,
    base_seed: int = 2026122904,
    ecology: dict[str, int | float] | None = None,
) -> dict[str, Any]:
    """Run complete Step 4 functional memory investigation on native_energy descendants."""
    t0 = time.perf_counter()
    require(episodes >= 4, "need at least 4 matched episodes per organism")
    require(warmup_ticks >= 12, "need warmup_ticks >= 12 for lag-7 and prefix perturbations")
    require(64 <= living_horizon <= 256, "living_horizon must be in [64, 256]")

    eco = dict(DEFAULT_ECO)
    # Match the handoff campaign ecology automatically when present.
    if type(handoff.get("ecology")) is dict:
        for k in ("p_bad", "uptake_base", "movement_cost", "carrying_base", "carrying_variation", "growth_base", "growth_variation", "controller_cost"):
            if k in handoff["ecology"]:
                eco[k] = handoff["ecology"][k]
    if type(handoff.get("schedule")) is dict:
        dr = handoff["schedule"].get("dwell_range")
        if type(dr) is list and len(dr) == 2:
            eco["dwell_lo"], eco["dwell_hi"] = int(dr[0]), int(dr[1])
        if "blank_prob" in handoff["schedule"]:
            eco["blank_prob"] = float(handoff["schedule"]["blank_prob"])
    if ecology:
        eco.update(ecology)
    norm = sh.normalize_handoff(handoff)
    world_strata = sh.compute_world_strata(norm)
    chosen_true, chosen_false = _select_cohort(
        norm["descendants"],
        world_strata=world_strata,
        max_true_per_stratum=max_true_per_stratum,
        max_false_controls=max_false_controls,
        protected_origins=norm["protected_origins"],
    )

    true_results = [
        _evaluate_disposable_and_living(
            rec,
            episodes=episodes,
            warmup_ticks=warmup_ticks,
            living_horizon=living_horizon,
            base_seed=base_seed + idx * 10_000,
            eco=eco,
        )
        for idx, rec in enumerate(chosen_true)
    ]
    false_results = [
        _evaluate_disposable_and_living(
            rec,
            episodes=episodes,
            warmup_ticks=warmup_ticks,
            living_horizon=living_horizon,
            base_seed=base_seed + 5_000_000 + idx * 10_000,
            eco=eco,
        )
        for idx, rec in enumerate(chosen_false)
    ]

    true_summary = _cohort_summary(true_results, "self_connections_true")
    false_summary = _cohort_summary(false_results, "self_connections_false_control")
    verdict = _determine_verdict(true_summary, false_summary)

    counterexamples = [
        {
            "origin": r["origin"],
            "uid": r["uid"],
            "stratum": r["stratum"],
            "motif": r["motif"],
            "diag": r["diag"],
            "classification": r["classification"],
            "reset_net_energy_delta": r["living_continuation"]["arms"]["reset_hidden_state"]["net_energy_delta"]["mean_delta"],
            "scrambled_net_energy_delta": r["living_continuation"]["arms"]["scrambled_history"]["net_energy_delta"]["mean_delta"],
        }
        for r in true_results
        if r["classification"] != "beneficial_functional_memory"
    ]

    scientific_payload = {
        "schema": SCHEMA,
        "experimental_status": "unqualified",
        "erg_commissioned": False,
        "execution_authority": False,
        "max_rows": MAX_ROWS,
        "input_mode": "native_energy",
        "externally_supplied_computation": False,
        "native_sensors_unchanged": True,
        "source_handoff_sha256": digest(handoff),
        "protocol": {
            "episodes_per_organism": episodes,
            "warmup_ticks": warmup_ticks,
            "living_horizon_ticks": living_horizon,
            "ecology": eco,
            "base_seed": base_seed,
            "distinction": (
                "state_influences_behavior requires only action_change_rate > 0; "
                "beneficial_functional_memory requires state_influences_behavior AND "
                "CI95-supported positive net energy, spoilage avoidance, or survival "
                "against reset_hidden_state AND >=1 unbiased older-history counterfactual "
                "(older_history_replaced mean-flattened, scrambled_history, or recent_2_only) "
                "with zero contradicting negative arms. persistent_zero_ablation isolates "
                "ongoing closed-loop state control separately from >2-tick memory retention."
            ),
        },
        "verdict": verdict,
        "true_cohort_summary": true_summary,
        "false_control_summary": false_summary,
        "counterexamples": counterexamples,
        "counterexample_count": len(counterexamples),
        "organisms_true": true_results,
        "organisms_false": false_results,
    }
    sci_sha = digest(scientific_payload)
    elapsed = time.perf_counter() - t0
    exec_meta = {
        "elapsed_seconds": round(elapsed, 6),
        "timing_excluded_from_scientific_sha256": True,
    }
    return {
        **scientific_payload,
        "scientific_sha256": sci_sha,
        "sha256": sci_sha,
        "execution_metadata": exec_meta,
        "execution_metadata_sha256": digest(exec_meta),
        "envelope": seal("functional-memory", {"scientific_sha256": sci_sha}),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="EIMF Step 4 functional memory investigation")
    parser.add_argument("--handoff", required=True, help="Path to 1,024-origin handoff JSON")
    parser.add_argument("--out", required=True, help="Path to write sealed JSON report")
    parser.add_argument("--episodes", type=int, default=16)
    parser.add_argument("--warmup-ticks", type=int, default=32)
    parser.add_argument("--living-horizon", type=int, default=128)
    parser.add_argument("--max-true-per-stratum", type=int, default=8)
    parser.add_argument("--max-false-controls", type=int, default=12)
    args = parser.parse_args(argv)
    data = load(args.handoff)
    result = investigate_functional_memory(
        data,
        episodes=args.episodes,
        warmup_ticks=args.warmup_ticks,
        living_horizon=args.living_horizon,
        max_true_per_stratum=args.max_true_per_stratum,
        max_false_controls=args.max_false_controls,
    )
    Path(args.out).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {args.out} verdict={result['verdict']['verdict']} scientific_sha256={result['scientific_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
