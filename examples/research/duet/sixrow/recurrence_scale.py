"""1,024-origin native <=6-row self-connection study and causal diagonal ablation.

Implements:
- Step 1: 1,024 fresh independent paired origins (``self_connections=False`` vs
  ``True``) through ``4,096`` ticks with periodic sampling at
  ``[0, 256, 512, 1024, 2048, 4096]``, plus a preregistered random 128-origin
  ``8,192``-tick extended-horizon subset sampled at
  ``[0, 1024, 2048, 4096, 8192]``.
- Step 3: Verified selective diagonal checkpoint-fork intervention supporting
  four matched arms (``intact``, ``sham``, ``diag_ablated``, ``diag_flipped``)
  under ``freeze_mutations=True`` (pure causal effect of evolved diagonals) plus
  a 64-origin ``freeze_mutations=False`` mutation-on recovery check.

All evolving controllers stay strictly within ``1 <= rows <= 6`` using
``input_mode="native_energy"``, ``growth_mode="silent_copy"``, unchanged native
sensors and motor readout, ``experimental_status="unqualified"``, and
``erg_commissioned=False``. Default ``self_connections=False`` in ``contract``,
``runner``, and ``pilot`` remains unchanged.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import struct
import sys
import time
from typing import Any

from examples.research.duet.eimf import yield_bounds
from examples.research.duet.sixrow import (
    contract as cp,
    pilot,
    runner as sr,
)

SCHEMA_STUDY = "eiel.sixrow_self_connections_1024_causality.v1"
SCHEMA_HANDOFF = "eiel.sixrow_1024_handoff.v1"

DEFAULT_N_ORIGINS = 1024
DEFAULT_ORIGIN_BASE = 820_000_001
DEFAULT_ORIGIN_STRIDE = 1009
DEFAULT_PREREG_SEED = 2026122903
DEFAULT_PROTECTED_FRACTION = 0.25
DEFAULT_HORIZON = 4096
DEFAULT_SAMPLE_HORIZONS = (0, 256, 512, 1024, 2048, 4096)
DEFAULT_EXTENDED_ORIGINS = 128
DEFAULT_EXTENDED_HORIZON = 8192
DEFAULT_EXTENDED_SAMPLE_HORIZONS = (0, 1024, 2048, 4096, 8192)
DEFAULT_POST_FORK_TICKS = 2048
DEFAULT_WASHOUT_TICKS = 16
DEFAULT_RECOVERY_ORIGINS = 64
DEFAULT_BOOTSTRAP_REPS = 5000
DEFAULT_BOOTSTRAP_SEED = 2026122904

# Prior origin panels that this fresh 1,024-origin cohort MUST remain disjoint from.
_PRIOR_PANEL_RANGES = (
    ("wave2_pilot_256", 1_300_000_003, 1009, 256),
    ("item4_preview_64", 1_400_000_009, 1009, 64),
)

INTERVENTION_ARMS = ("intact", "sham", "diag_ablated", "diag_flipped")
INTERVENTION_MODES = {
    "intact": "none",
    "sham": "sham",
    "diag_ablated": "zero",
    "diag_flipped": "flip",
}
VALID_MODES = frozenset(INTERVENTION_MODES.values())


# ---------------------------------------------------------------------------
# Origin generation, preregistration, and exact statistical helpers
# ---------------------------------------------------------------------------

def build_fresh_origins(
    n_origins: int = DEFAULT_N_ORIGINS,
    *,
    origin_base: int = DEFAULT_ORIGIN_BASE,
    origin_stride: int = DEFAULT_ORIGIN_STRIDE,
) -> list[int]:
    if n_origins < 1 or n_origins > 1024:
        raise ValueError(f"n_origins must be in [1, 1024], got {n_origins}")
    origins = [origin_base + i * origin_stride for i in range(n_origins)]
    if origins[0] < 1 or origins[-1] >= 2**31:
        raise ValueError("origin IDs out of positive int32 bounds")
    origin_set = set(origins)
    for label, p_base, p_stride, p_n in _PRIOR_PANEL_RANGES:
        prior = {p_base + i * p_stride for i in range(p_n)}
        overlap = origin_set & prior
        if overlap:
            raise ValueError(f"origin cohort overlaps prior panel {label}: {sorted(overlap)[:4]}")
    return origins


def select_random_subset(
    origins: list[int],
    count: int,
    *,
    seed: int,
    tag: str,
) -> list[int]:
    if count < 0 or count > len(origins):
        raise ValueError(f"subset count {count} outside [0, {len(origins)}]")
    ranked = sorted(
        origins,
        key=lambda o: sha256(f"{tag}:{seed}:{o}".encode("utf-8")).digest(),
    )
    return sorted(ranked[:count])


def exact_sign_test(diffs: list[float]) -> dict[str, Any]:
    """Exact two-sided binomial sign test over nonzero paired differences."""
    pos = sum(1 for d in diffs if d > 0)
    neg = sum(1 for d in diffs if d < 0)
    ties = len(diffs) - pos - neg
    n_nz = pos + neg
    if n_nz == 0:
        p_val = 1.0
    else:
        k = min(pos, neg)
        denom = 2.0 ** n_nz if n_nz <= 1022 else None
        if denom is not None:
            tail = sum(math.comb(n_nz, i) for i in range(k + 1)) / denom
        else:
            # Log-domain exact sum avoids float overflow for >1,022 nonzero pairs.
            log_2n = n_nz * math.log(2.0)
            tail = sum(
                math.exp(math.lgamma(n_nz + 1) - math.lgamma(i + 1) - math.lgamma(n_nz - i + 1) - log_2n)
                for i in range(k + 1)
            )
        p_val = min(1.0, 2.0 * tail)
    return {
        "n_total": len(diffs),
        "wins": pos,
        "ties": ties,
        "losses": neg,
        "n_nonzero": n_nz,
        "p_two_sided": float(p_val),
    }


def paired_bootstrap_ci95(
    diffs: list[float],
    *,
    n_boot: int = DEFAULT_BOOTSTRAP_REPS,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Deterministic paired percentile bootstrap 95% CI for mean difference."""
    n = len(diffs)
    if n == 0:
        return {"n": 0, "mean": 0.0, "ci95": [0.0, 0.0], "n_boot": n_boot, "seed": seed}
    mean_obs = sum(diffs) / n
    if n == 1 or all(d == diffs[0] for d in diffs):
        return {
            "n": n,
            "mean": float(mean_obs),
            "ci95": [float(mean_obs), float(mean_obs)],
            "n_boot": n_boot,
            "seed": seed,
        }
    rng = random.Random(seed)
    means = [sum(rng.choices(diffs, k=n)) / n for _ in range(n_boot)]
    means.sort()
    lo_idx = int(math.floor(0.025 * (n_boot - 1)))
    hi_idx = int(math.ceil(0.975 * (n_boot - 1)))
    return {
        "n": n,
        "mean": float(mean_obs),
        "ci95": [float(means[lo_idx]), float(means[hi_idx])],
        "n_boot": n_boot,
        "seed": seed,
    }


def paired_summary(
    diffs: list[float],
    *,
    n_boot: int = DEFAULT_BOOTSTRAP_REPS,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, Any]:
    boot = paired_bootstrap_ci95(diffs, n_boot=n_boot, seed=seed)
    st = exact_sign_test(diffs)
    return {
        "n": len(diffs),
        "mean_delta": boot["mean"],
        "ci95": boot["ci95"],
        "wins": st["wins"],
        "ties": st["ties"],
        "losses": st["losses"],
        "sign_test_p_two_sided": st["p_two_sided"],
        "n_boot": n_boot,
        "bootstrap_seed": seed,
    }


def _cp_rate(successes: int, assigned: int) -> dict[str, Any]:
    yb = yield_bounds.interval(successes, assigned, missing=0, endpoints=1)
    return {
        "successes": successes,
        "assigned": assigned,
        "rate": successes / assigned if assigned else 0.0,
        "cp95": yb["interval"],
        "one_sided_upper": yb["one_sided_upper"],
    }


def _rate(num: int, den: int) -> float:
    return (num / den) if den > 0 else 0.0


# ---------------------------------------------------------------------------
# Compact state metrics extraction and selective diagonal fork intervention
# ---------------------------------------------------------------------------

def _extract_world_metrics(state: bytes, *, origin: int, self_connections: bool) -> dict[str, Any]:
    """Extract exact world metrics directly from canonical state bytes."""
    if len(state) != cp.CANONICAL_BYTES:
        raise ValueError(f"invalid state size {len(state)} != {cp.CANONICAL_BYTES}")
    h = struct.unpack_from("<24Q", state, cp.W32_HEADER_OFFSET)
    if h[4] != 0 or h[3] + h[16] != 256 + h[15] or h[2] != 257 + h[15] or h[1] != h[5]:
        raise ValueError(f"world invariant violation for origin={origin}")

    def _sum_u32(name: str) -> int:
        return sum(struct.unpack_from(f"<{cp.CAPACITY}I", state, cp.OVERLAY_LAYOUT[name][0]))

    def _sum_i32(name: str) -> int:
        return sum(struct.unpack_from(f"<{cp.CAPACITY}i", state, cp.OVERLAY_LAYOUT[name][0]))

    alive_words = struct.unpack_from("<16I", state, cp.W32_ALIVE_OFFSET)
    g_off = cp.OVERLAY_LAYOUT["gen_depth"][0]
    d_off = cp.OVERLAY_LAYOUT["diag"][0]
    n_off = cp.OVERLAY_LAYOUT["net"][0]
    max_depth = 0
    living_desc = 0
    diag_nonzero_agents = 0
    diag_pos_edges = 0
    diag_neg_edges = 0
    diag_pos_agents = 0
    diag_neg_agents = 0
    width_hist: dict[str, int] = {}
    for slot in range(cp.CAPACITY):
        if not ((alive_words[slot >> 5] >> (slot & 31)) & 1):
            continue
        d = struct.unpack_from("<I", state, g_off + slot * 4)[0]
        if d > max_depth:
            max_depth = d
        if d > 0:
            living_desc += 1
        width = int(state[n_off + slot * cp.NET_BYTES + 87])
        k_w = str(width)
        width_hist[k_w] = width_hist.get(k_w, 0) + 1
        d_vals = struct.unpack_from("<6b", state, d_off + slot * cp.MAX_ROWS)
        has_pos = False
        has_neg = False
        for i in range(width):
            v = d_vals[i]
            if v > 0:
                diag_pos_edges += 1
                has_pos = True
            elif v < 0:
                diag_neg_edges += 1
                has_neg = True
        if has_pos or has_neg:
            diag_nonzero_agents += 1
        if has_pos:
            diag_pos_agents += 1
        if has_neg:
            diag_neg_agents += 1

    good_gathers = _sum_u32("good_gathers")
    bad_gathers = _sum_u32("bad_gathers")
    denom = good_gathers + bad_gathers
    intake_sum = _sum_i32("intake_sum")
    paid = _sum_u32("paid")
    alive = int(h[3])
    return {
        "origin": int(origin),
        "self_connections": bool(self_connections),
        "tick": int(h[1]),
        "physical_ticks": int(h[1]),
        "alive": alive,
        "extinct": (alive == 0),
        "births": int(h[15]),
        "deaths": int(h[16]),
        "living_descendants": living_desc,
        "max_gen_depth": max_depth,
        "native_mutations": int(h[17]),
        "controller_mutations": _sum_u32("mutations"),
        "point_changes": _sum_u32("point_changes"),
        "additions": _sum_u32("additions"),
        "deletions": _sum_u32("deletions"),
        "growth_eligible": _sum_u32("growth_eligible"),
        "diag_copies": _sum_u32("diag_copies"),
        "diag_nonzero_agents": diag_nonzero_agents,
        "diag_pos_agents": diag_pos_agents,
        "diag_neg_agents": diag_neg_agents,
        "diag_pos_edges": diag_pos_edges,
        "diag_neg_edges": diag_neg_edges,
        "lag7_probes": _sum_u32("lag7_probes"),
        "lag7_hidden_delta": _sum_u32("lag7_hidden_delta"),
        "lag7_score_delta": _sum_u32("lag7_score_delta"),
        "lag7_action_delta": _sum_u32("lag7_action_delta"),
        "decisions": _sum_u32("decisions"),
        "gathers": _sum_u32("gathers"),
        "good_gathers": good_gathers,
        "bad_gathers": bad_gathers,
        "empty_gathers": _sum_u32("empty_gathers"),
        "rests": _sum_u32("rests"),
        "moves": _sum_u32("moves"),
        "paid": paid,
        "intake_sum": intake_sum,
        "net_energy": intake_sum - paid,
        "good_gather_rate": _rate(good_gathers, denom),
        "spoiled_gather_rate": _rate(bad_gathers, denom),
        "row_width_histogram": dict(sorted(width_hist.items())),
        "digest": sha256(state).hexdigest(),
    }


def _extract_allowed_diag_offsets(state: bytes) -> set[int]:
    """Return the exact byte offsets belonging to ``link(i, i)`` alleles and ``diag[i]`` on living slots."""
    allowed: set[int] = set()
    alive_words = struct.unpack_from("<16I", state, cp.W32_ALIVE_OFFSET)
    genes_off = cp.OVERLAY_LAYOUT["genes"][0]
    diag_off = cp.OVERLAY_LAYOUT["diag"][0]
    for slot in range(cp.CAPACITY):
        if not ((alive_words[slot >> 5] >> (slot & 31)) & 1):
            continue
        g0 = genes_off + slot * cp.GENES_BYTES
        size0 = int(state[g0 + 90])
        size1 = int(state[g0 + cp.STRAND_BYTES + 90])
        width = max(size0, size1)
        for i in range(width):
            li = cp.link_index(i, i)
            if li < cp.OFFSETS[size0]:
                allowed.add(g0 + li)
            if li < cp.OFFSETS[size1]:
                allowed.add(g0 + cp.STRAND_BYTES + li)
            allowed.add(diag_off + slot * cp.MAX_ROWS + i)
    return allowed


def verify_fork_isolation(intact_state: bytes, forked_state: bytes, mode: str) -> dict[str, Any]:
    """Verify bit-for-bit isolation of a selective diagonal fork transform."""
    if mode not in VALID_MODES:
        raise ValueError(f"unsupported diag intervention mode {mode!r}")
    if len(intact_state) != cp.CANONICAL_BYTES or len(forked_state) != cp.CANONICAL_BYTES:
        raise ValueError("canonical state length mismatch during fork verification")
    if mode in ("none", "sham"):
        if intact_state != forked_state:
            raise ValueError(f"mode={mode!r} altered state bytes (must be bit-for-bit identical)")
        return {
            "mode": mode,
            "bytes_changed": 0,
            "forbidden_bytes_changed": 0,
            "w32_bytes_changed": 0,
            "net_bytes_changed": 0,
            "hist_bytes_changed": 0,
            "sched_bytes_changed": 0,
        }
    allowed = _extract_allowed_diag_offsets(intact_state)
    changed_indices = [i for i in range(cp.CANONICAL_BYTES) if intact_state[i] != forked_state[i]]
    forbidden = [i for i in changed_indices if i not in allowed]
    if forbidden:
        raise ValueError(
            f"mode={mode!r} mutated {len(forbidden)} non-diagonal bytes (first={forbidden[0]})"
        )
    # Double-check exact per-slot diagonal semantics on every living slot.
    alive_words = struct.unpack_from("<16I", intact_state, cp.W32_ALIVE_OFFSET)
    genes_off = cp.OVERLAY_LAYOUT["genes"][0]
    diag_off = cp.OVERLAY_LAYOUT["diag"][0]
    for slot in range(cp.CAPACITY):
        if not ((alive_words[slot >> 5] >> (slot & 31)) & 1):
            continue
        g0 = genes_off + slot * cp.GENES_BYTES
        size0 = int(intact_state[g0 + 90])
        size1 = int(intact_state[g0 + cp.STRAND_BYTES + 90])
        width = max(size0, size1)
        for i in range(width):
            li = cp.link_index(i, i)
            for s_off, s_size in ((g0, size0), (g0 + cp.STRAND_BYTES, size1)):
                if li < cp.OFFSETS[s_size]:
                    old_v = struct.unpack_from("<b", intact_state, s_off + li)[0]
                    new_v = struct.unpack_from("<b", forked_state, s_off + li)[0]
                    exp_v = 0 if mode == "zero" else -old_v
                    if new_v != exp_v:
                        raise ValueError(
                            f"slot {slot} row {i} allele mismatch: got {new_v}, expected {exp_v}"
                        )
            old_d = struct.unpack_from("<b", intact_state, diag_off + slot * cp.MAX_ROWS + i)[0]
            new_d = struct.unpack_from("<b", forked_state, diag_off + slot * cp.MAX_ROWS + i)[0]
            exp_d = 0 if mode == "zero" else -old_d
            if new_d != exp_d:
                raise ValueError(
                    f"slot {slot} row {i} diag mismatch: got {new_d}, expected {exp_d}"
                )
    return {
        "mode": mode,
        "bytes_changed": len(changed_indices),
        "forbidden_bytes_changed": 0,
        "w32_bytes_changed": 0,
        "net_bytes_changed": 0,
        "hist_bytes_changed": 0,
        "sched_bytes_changed": 0,
    }


def fork_checkpoint_diag_intervention(
    blob: bytes,
    *,
    source_digest: str,
    assignment_digest: str,
    horizon_ticks: int,
    config_bytes: bytes,
    intervention: str,
) -> tuple[bytes, dict[str, Any]]:
    """Transform a sealed ``DUET_SIXROW_CKPT_V1`` checkpoint by selective diagonal edit.

    Supported ``intervention`` values:
    - ``"none"``: return raw checkpoint unmodified.
    - ``"sham"``: unpack, run the identical living-slot pass with zero edits,
      repack, seal, and verify (MUST equal input bytes bit-for-bit).
    - ``"zero"``: zero ``link(i, i)`` alleles and ``diag[i]`` on all living slots.
    - ``"flip"``: negate ``link(i, i)`` alleles and ``diag[i]`` on all living slots.
    """
    if intervention not in VALID_MODES:
        raise ValueError(f"unsupported intervention {intervention!r}; expected {sorted(VALID_MODES)}")
    intact_state, next_tick = cp.restore_checkpoint(
        blob,
        source_digest=source_digest,
        assignment_digest=assignment_digest,
        horizon_ticks=horizon_ticks,
        config_bytes=config_bytes,
    )
    cfg_map = dict(zip(cp.CONFIG_FIELDS, struct.unpack(cp.CONFIG_FMT, config_bytes)))
    if intervention in ("zero", "flip") and cfg_map["self_connections"] != 1:
        raise ValueError("selective diagonal intervention requires self_connections=True checkpoint")
    if intervention == "none":
        return blob, {
            "intervention": "none",
            "tick": next_tick,
            "bytes_changed": 0,
            "forbidden_bytes_changed": 0,
            "alleles_modified": 0,
            "diag_entries_modified": 0,
        }

    buf = bytearray(intact_state)
    alive_words = struct.unpack_from("<16I", buf, cp.W32_ALIVE_OFFSET)
    genes_off = cp.OVERLAY_LAYOUT["genes"][0]
    diag_off = cp.OVERLAY_LAYOUT["diag"][0]
    living_slots = 0
    diag_nonzero_before = 0
    diag_nonzero_after = 0
    diag_pos_before = 0
    diag_neg_before = 0
    alleles_modified = 0
    diag_entries_modified = 0

    for slot in range(cp.CAPACITY):
        if not ((alive_words[slot >> 5] >> (slot & 31)) & 1):
            continue
        living_slots += 1
        g0 = genes_off + slot * cp.GENES_BYTES
        size0 = int(buf[g0 + 90])
        size1 = int(buf[g0 + cp.STRAND_BYTES + 90])
        width = max(size0, size1)
        slot_nz_before = False
        slot_nz_after = False
        for i in range(width):
            li = cp.link_index(i, i)
            d_pos = diag_off + slot * cp.MAX_ROWS + i
            old_d = struct.unpack_from("<b", buf, d_pos)[0]
            if old_d > 0:
                diag_pos_before += 1
                slot_nz_before = True
            elif old_d < 0:
                diag_neg_before += 1
                slot_nz_before = True
            if intervention == "sham":
                new_d = old_d
            elif intervention == "zero":
                for s_off, s_size in ((g0, size0), (g0 + cp.STRAND_BYTES, size1)):
                    if li < cp.OFFSETS[s_size]:
                        old_v = struct.unpack_from("<b", buf, s_off + li)[0]
                        if old_v != 0:
                            alleles_modified += 1
                        struct.pack_into("<b", buf, s_off + li, 0)
                new_d = 0
                if old_d != 0:
                    diag_entries_modified += 1
                struct.pack_into("<b", buf, d_pos, 0)
            else:  # flip
                for s_off, s_size in ((g0, size0), (g0 + cp.STRAND_BYTES, size1)):
                    if li < cp.OFFSETS[s_size]:
                        old_v = struct.unpack_from("<b", buf, s_off + li)[0]
                        new_v = -old_v
                        if not (-3 <= new_v <= 3):
                            raise ValueError(f"flipped allele out of range: {new_v}")
                        if new_v != old_v:
                            alleles_modified += 1
                        struct.pack_into("<b", buf, s_off + li, new_v)
                new_d = -old_d
                if new_d != old_d:
                    diag_entries_modified += 1
                struct.pack_into("<b", buf, d_pos, new_d)
            if new_d != 0:
                slot_nz_after = True
        if slot_nz_before:
            diag_nonzero_before += 1
        if slot_nz_after:
            diag_nonzero_after += 1

    forked_state = bytes(buf)
    iso = verify_fork_isolation(intact_state, forked_state, intervention)
    forked_blob = cp.seal_checkpoint(
        forked_state,
        source_digest=source_digest,
        assignment_digest=assignment_digest,
        horizon_ticks=horizon_ticks,
        next_tick=next_tick,
        config_bytes=config_bytes,
    )
    if intervention == "sham" and forked_blob != blob:
        raise ValueError("sham fork checkpoint bytes diverged from intact checkpoint")
    return forked_blob, {
        "intervention": intervention,
        "tick": next_tick,
        "living_slots": living_slots,
        "diag_nonzero_slots_before": diag_nonzero_before,
        "diag_nonzero_slots_after": diag_nonzero_after,
        "diag_pos_edges_before": diag_pos_before,
        "diag_neg_edges_before": diag_neg_before,
        "alleles_modified": alleles_modified,
        "diag_entries_modified": diag_entries_modified,
        **iso,
    }


def _last_action_mismatch_rate(state_a: bytes, state_b: bytes) -> dict[str, Any]:
    """Compare last recorded actions on simultaneously alive shared slots."""
    alive_a = struct.unpack_from("<16I", state_a, cp.W32_ALIVE_OFFSET)
    alive_b = struct.unpack_from("<16I", state_b, cp.W32_ALIVE_OFFSET)
    last_off = cp.OVERLAY_LAYOUT["last"][0]
    shared = 0
    comparable = 0
    action_diff = 0
    offset_diff = 0
    for slot in range(cp.CAPACITY):
        is_a = (alive_a[slot >> 5] >> (slot & 31)) & 1
        is_b = (alive_b[slot >> 5] >> (slot & 31)) & 1
        if not (is_a and is_b):
            continue
        shared += 1
        uid_a = struct.unpack_from("<Q", state_a, cp.W32_UID_OFFSET + slot * 8)[0]
        uid_b = struct.unpack_from("<Q", state_b, cp.W32_UID_OFFSET + slot * 8)[0]
        if uid_a != uid_b:
            continue
        obs_a = struct.unpack_from(cp.OBS_FMT, state_a, last_off + slot * cp.OBS_BYTES)
        obs_b = struct.unpack_from(cp.OBS_FMT, state_b, last_off + slot * cp.OBS_BYTES)
        if obs_a[0] < 0 or obs_b[0] < 0 or obs_a[0] != obs_b[0]:
            continue
        comparable += 1
        if obs_a[4] != obs_b[4]:
            action_diff += 1
        if obs_a[31:38] != obs_b[31:38]:
            offset_diff += 1
    return {
        "shared_living_slots": shared,
        "comparable_decisions": comparable,
        "action_mismatches": action_diff,
        "action_mismatch_rate": _rate(action_diff, comparable),
        "offset_mismatches": offset_diff,
        "offset_mismatch_rate": _rate(offset_diff, comparable),
    }


def _action_mix_l1(pf_a: dict[str, int], pf_b: dict[str, int]) -> float:
    """Total-variation L1 divergence in [0, 1] between post-fork action mixes."""
    keys = ("post_fork_rests", "post_fork_moves", "post_fork_gathers")
    tot_a = sum(pf_a[k] for k in keys)
    tot_b = sum(pf_b[k] for k in keys)
    if tot_a == 0 and tot_b == 0:
        return 0.0
    if tot_a == 0 or tot_b == 0:
        return 1.0
    return 0.5 * sum(abs(pf_a[k] / tot_a - pf_b[k] / tot_b) for k in keys)


def _post_fork_delta(m_fork: dict[str, Any], m_end: dict[str, Any]) -> dict[str, Any]:
    good = m_end["good_gathers"] - m_fork["good_gathers"]
    bad = m_end["bad_gathers"] - m_fork["bad_gathers"]
    rests = m_end["rests"] - m_fork["rests"]
    moves = m_end["moves"] - m_fork["moves"]
    gathers = m_end["gathers"] - m_fork["gathers"]
    denom = good + bad
    return {
        "survived": not m_end["extinct"],
        "alive_end": m_end["alive"],
        "post_fork_ticks": m_end["physical_ticks"] - m_fork["physical_ticks"],
        "post_fork_births": m_end["births"] - m_fork["births"],
        "post_fork_deaths": m_end["deaths"] - m_fork["deaths"],
        "post_fork_net_energy": m_end["net_energy"] - m_fork["net_energy"],
        "post_fork_good_gathers": good,
        "post_fork_bad_gathers": bad,
        "post_fork_empty_gathers": m_end["empty_gathers"] - m_fork["empty_gathers"],
        "post_fork_gathers": gathers,
        "post_fork_rests": rests,
        "post_fork_moves": moves,
        "post_fork_decisions": m_end["decisions"] - m_fork["decisions"],
        "post_fork_good_gather_rate": _rate(good, denom),
        "post_fork_spoiled_gather_rate": _rate(bad, denom),
        "post_fork_native_mutations": m_end["native_mutations"] - m_fork["native_mutations"],
        "post_fork_controller_mutations": m_end["controller_mutations"] - m_fork["controller_mutations"],
        "post_fork_diag_copies": m_end["diag_copies"] - m_fork["diag_copies"],
        "post_fork_lag7_probes": m_end["lag7_probes"] - m_fork["lag7_probes"],
        "post_fork_lag7_hidden_delta": m_end["lag7_hidden_delta"] - m_fork["lag7_hidden_delta"],
        "post_fork_lag7_score_delta": m_end["lag7_score_delta"] - m_fork["lag7_score_delta"],
        "post_fork_lag7_action_delta": m_end["lag7_action_delta"] - m_fork["lag7_action_delta"],
        "diag_nonzero_agents_end": m_end["diag_nonzero_agents"],
        "diag_pos_edges_end": m_end["diag_pos_edges"],
        "diag_neg_edges_end": m_end["diag_neg_edges"],
        "max_gen_depth_end": m_end["max_gen_depth"],
        "digest_end": m_end["digest"],
    }


def _compact_agent_for_handoff(
    agent: dict[str, Any],
    *,
    origin: int,
    self_connections: bool,
    horizon_ticks: int,
    sample_tick: int,
    origin_stratum: str,
    protected: bool,
    extinct_at_terminal: bool,
    alive_at_sample: bool,
    origin_cohort: str,
    ablation_outcome: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Flatten exported agent into a self-contained handoff record."""
    sw = agent["sixrow_weights"]
    rec: dict[str, Any] = {
        "origin": int(origin),
        "origin_cohort": origin_cohort,
        "self_connections": bool(self_connections),
        "horizon_ticks": int(horizon_ticks),
        "sample_tick": int(sample_tick),
        "origin_stratum": origin_stratum,
        "sample_stratum": agent["sample_stratum"],
        "protected": bool(protected),
        "extinct": bool(extinct_at_terminal),
        "alive_at_sample": bool(alive_at_sample),
        "uid": agent["uid"],
        "ancestry": {
            "uid": agent["uid"],
            "parent_a_uid": agent["parent_a_uid"],
            "parent_b_uid": agent["parent_b_uid"],
            "generation_depth": agent["generation_depth"],
        },
        "age": agent["age"],
        "slot": agent["slot"],
        "rows": sw["rows"],
        "max_rows": sw["max_rows"],
        "strand_a": sw["strand_a"],
        "strand_b": sw["strand_b"],
        "strand_a_size": sw["strand_a_size"],
        "strand_b_size": sw["strand_b_size"],
        "silent": sw["silent"],
        "diag": sw["diag"],
        "marks_a": sw["marks_a"],
        "marks_b": sw["marks_b"],
        "native_policy_weights": agent["native_policy_weights"],
        "physiology": agent["physiology"],
        "private_state": agent["private_state"],
        "features_and_logits": agent["features_and_logits"],
        "mutations": agent["mutations"],
        "exposure": agent["exposure"],
    }
    if ablation_outcome is not None:
        rec["ablation_outcome"] = ablation_outcome
    return rec


# ---------------------------------------------------------------------------
# Single-session staged CUDA/CPU execution helpers
# ---------------------------------------------------------------------------

def _run_staged_panel(
    lib: Any,
    req: dict[str, Any],
    *,
    source: str,
    sample_horizons: list[int],
    capture_ckpt_ticks: set[int] | None = None,
    sample_size_by_origin: dict[int, int] | None = None,
    default_sample_size: int = 2,
    timing: dict[str, float],
) -> tuple[dict[int, dict[int, dict[str, Any]]], dict[int, dict[int, dict[str, Any]]], dict[tuple[int, int], bytes]]:
    """Run ``req['origins']`` on ``req['arms'] == ['active']`` stopping cleanly at ``sample_horizons``.

    Returns:
      ``metrics_by_origin[origin][tick]`` -> world metric dict
      ``samples_by_origin[origin][tick]`` -> ``export_descendants`` dict
      ``captured_ckpts[(origin, tick)]`` -> sealed ``DUET_SIXROW_CKPT_V1`` bytes
    """
    origins = req["origins"]
    if req["arms"] != ["active"]:
        raise ValueError("staged panel expects single evolving arm ['active']")
    cuda = req["backend"] == "cuda"
    horizon = req["horizon_ticks"]
    ordered_ticks = sorted(set(sample_horizons))
    if not ordered_ticks or ordered_ticks[0] != 0 or ordered_ticks[-1] != horizon:
        raise ValueError(f"sample_horizons must span [0, ..., {horizon}], got {ordered_ticks}")
    capture = capture_ckpt_ticks or set()
    size = req["batch_width"]

    metrics_by_origin: dict[int, dict[int, dict[str, Any]]] = {o: {} for o in origins}
    samples_by_origin: dict[int, dict[int, dict[str, Any]]] = {o: {} for o in origins}
    captured_ckpts: dict[tuple[int, int], bytes] = {}
    sc_flag = bool(req["self_connections"])

    with sr._device_ctx(lib, min(size, len(origins)), cuda) as handle, \
            ThreadPoolExecutor(max_workers=req["workers"]) as pool:
        for base in range(0, len(origins), size):
            sub = origins[base:base + size]
            configs = [cp.pack_config(req, o, "active") for o in sub]
            asg_digests = [cp.assignment_sha256(req, o, "active") for o in sub]
            batch = sr._BatchBuffers(configs)
            t0 = time.perf_counter()
            for i in range(len(sub)):
                rc = lib.founders(*batch.lanes[i])
                if rc != 0:
                    raise RuntimeError(f"sixrow founders rejected origin={sub[i]} (rc={rc})")
            timing["setup"] += time.perf_counter() - t0

            def _record_tick(tick_val: int) -> None:
                t_v = time.perf_counter()
                for i, origin in enumerate(sub):
                    state = batch.state(i)
                    m = _extract_world_metrics(state, origin=origin, self_connections=sc_flag)
                    metrics_by_origin[origin][tick_val] = m
                    ss = default_sample_size if sample_size_by_origin is None else sample_size_by_origin.get(origin, default_sample_size)
                    if ss > 0 and not m["extinct"]:
                        samples_by_origin[origin][tick_val] = sr.export_descendants(
                            state, origin=origin, arm="active", sample_size=ss, tick=tick_val,
                        )
                    if tick_val in capture:
                        blob = cp.seal_checkpoint(
                            state,
                            source_digest=source,
                            assignment_digest=asg_digests[i],
                            horizon_ticks=horizon,
                            next_tick=m["physical_ticks"],
                            config_bytes=configs[i],
                        )
                        captured_ckpts[(origin, tick_val)] = blob
                timing["verification"] += time.perf_counter() - t_v

            _record_tick(0)
            upload = True
            cursor = 0
            for tick_val in ordered_ticks[1:]:
                steps = tick_val - cursor
                upload = sr._advance_batch(lib, handle, batch, steps, req, upload, pool, timing)
                cursor = tick_val
                _record_tick(tick_val)
    return metrics_by_origin, samples_by_origin, captured_ckpts


def _run_fork_continuation_batch(
    lib: Any,
    req_template: dict[str, Any],
    *,
    source: str,
    fork_ckpts: dict[int, bytes],
    fork_tick: int,
    post_fork_ticks: int,
    washout_ticks: int,
    freeze_mutations: bool,
    timing: dict[str, float],
) -> dict[str, Any]:
    """Fork every checkpoint in ``fork_ckpts`` into all 4 matched arms and advance."""
    origins = sorted(fork_ckpts)
    if not origins:
        raise ValueError("fork_ckpts is empty")
    horizon = req_template["horizon_ticks"]
    end_tick = fork_tick + post_fork_ticks
    if end_tick > horizon:
        raise ValueError(f"fork_tick + post_fork_ticks ({end_tick}) > horizon_ticks ({horizon})")
    wash_tick = min(end_tick, fork_tick + washout_ticks)
    cuda = req_template["backend"] == "cuda"
    batch_width = min(req_template["batch_width"], max(1, len(origins) * len(INTERVENTION_ARMS)))

    # Build transformed checkpoints and verify isolation + sham bitwise identity.
    lanes_meta: list[tuple[int, str, bytes, bytes, str, dict[str, Any], dict[str, Any]]] = []
    fork_metrics_by_arm: dict[tuple[int, str], dict[str, Any]] = {}
    for origin in origins:
        cfg_bytes = cp.pack_config(req_template, origin, "active")
        asg_digest = cp.assignment_sha256(req_template, origin, "active")
        intact_blob = fork_ckpts[origin]
        for arm in INTERVENTION_ARMS:
            mode = INTERVENTION_MODES[arm]
            forked_blob, edit_info = fork_checkpoint_diag_intervention(
                intact_blob,
                source_digest=source,
                assignment_digest=asg_digest,
                horizon_ticks=horizon,
                config_bytes=cfg_bytes,
                intervention=mode,
            )
            if arm == "sham" and forked_blob != intact_blob:
                raise ValueError(f"sham fork checkpoint != intact on origin={origin}")
            state_f, cur = cp.restore_checkpoint(
                forked_blob,
                source_digest=source,
                assignment_digest=asg_digest,
                horizon_ticks=horizon,
                config_bytes=cfg_bytes,
                expected_next_tick=fork_tick,
            )
            if cur != fork_tick:
                raise ValueError(f"unexpected fork tick {cur} != {fork_tick}")
            fm = _extract_world_metrics(state_f, origin=origin, self_connections=True)
            if arm == "diag_ablated" and fm["diag_nonzero_agents"] != 0:
                raise ValueError(f"diag_ablated still has nonzero diag on origin={origin}")
            fork_metrics_by_arm[(origin, arm)] = fm
            lanes_meta.append((origin, arm, cfg_bytes, state_f, asg_digest, edit_info, fm))

    wash_states: dict[tuple[int, str], bytes] = {}
    wash_metrics: dict[tuple[int, str], dict[str, Any]] = {}
    end_states: dict[tuple[int, str], bytes] = {}
    end_metrics: dict[tuple[int, str], dict[str, Any]] = {}

    with sr._device_ctx(lib, batch_width, cuda) as handle, \
            ThreadPoolExecutor(max_workers=req_template["workers"]) as pool:
        for base in range(0, len(lanes_meta), batch_width):
            sub = lanes_meta[base:base + batch_width]
            batch = sr._BatchBuffers([x[2] for x in sub])
            t0 = time.perf_counter()
            for i, x in enumerate(sub):
                batch.load(i, x[3])
            timing["setup"] += time.perf_counter() - t0
            upload = True
            cursor = fork_tick
            targets = sorted({wash_tick, end_tick})
            for tgt in targets:
                steps = tgt - cursor
                upload = sr._advance_batch(
                    lib, handle, batch, steps, req_template, upload, pool, timing,
                    freeze_mutations=freeze_mutations,
                )
                cursor = tgt
                t_v = time.perf_counter()
                for i, x in enumerate(sub):
                    origin, arm, cfg_bytes = x[0], x[1], x[2]
                    st = batch.state(i)
                    cp.verify_state_invariants(
                        st, expected_config=cfg_bytes, horizon_ticks=horizon,
                    )
                    m = _extract_world_metrics(st, origin=origin, self_connections=True)
                    if tgt == wash_tick:
                        wash_states[(origin, arm)] = st
                        wash_metrics[(origin, arm)] = m
                    if tgt == end_tick:
                        end_states[(origin, arm)] = st
                        end_metrics[(origin, arm)] = m
                timing["verification"] += time.perf_counter() - t_v

    # Assemble per-origin verification and comparisons.
    per_origin: list[dict[str, Any]] = []
    edit_by_key = {(x[0], x[1]): x[5] for x in lanes_meta}
    all_sham_exact = True
    max_frozen_mut_delta = 0
    max_ablated_diag_end = 0
    max_ablated_post_wash_lag7 = 0

    for origin in origins:
        if wash_states[(origin, "intact")] != wash_states[(origin, "sham")]:
            all_sham_exact = False
            raise ValueError(f"intact != sham at washout tick {wash_tick} on origin={origin}")
        if end_states[(origin, "intact")] != end_states[(origin, "sham")]:
            all_sham_exact = False
            raise ValueError(f"intact != sham at end tick {end_tick} on origin={origin}")
        arms_pf: dict[str, dict[str, Any]] = {}
        for arm in INTERVENTION_ARMS:
            fm = fork_metrics_by_arm[(origin, arm)]
            wm = wash_metrics[(origin, arm)]
            em = end_metrics[(origin, arm)]
            pf = _post_fork_delta(fm, em)
            pw_lag7_h = em["lag7_hidden_delta"] - wm["lag7_hidden_delta"]
            pw_lag7_s = em["lag7_score_delta"] - wm["lag7_score_delta"]
            pw_lag7_a = em["lag7_action_delta"] - wm["lag7_action_delta"]
            pf["post_washout_lag7_hidden_delta"] = pw_lag7_h
            pf["post_washout_lag7_score_delta"] = pw_lag7_s
            pf["post_washout_lag7_action_delta"] = pw_lag7_a
            pf["washout_digest"] = wm["digest"]
            if freeze_mutations:
                md = pf["post_fork_native_mutations"] + pf["post_fork_controller_mutations"]
                max_frozen_mut_delta = max(max_frozen_mut_delta, md)
                if md != 0:
                    raise ValueError(f"freeze_mutations=True mutated origin={origin} arm={arm} delta={md}")
            if arm == "diag_ablated" and freeze_mutations:
                max_ablated_diag_end = max(max_ablated_diag_end, pf["diag_nonzero_agents_end"])
                max_ablated_post_wash_lag7 = max(
                    max_ablated_post_wash_lag7, pw_lag7_h, pw_lag7_s, pw_lag7_a
                )
                if pf["diag_nonzero_agents_end"] != 0:
                    raise ValueError(f"diag_ablated grew nonzero diag under freeze_mutations on origin={origin}")
                if pw_lag7_h != 0 or pw_lag7_s != 0 or pw_lag7_a != 0:
                    raise ValueError(
                        f"diag_ablated retained post-washout lag7 delta on origin={origin}: "
                        f"h={pw_lag7_h} s={pw_lag7_s} a={pw_lag7_a}"
                    )
            arms_pf[arm] = pf

        # Divergence relative to intact.
        div_abl_wash = _last_action_mismatch_rate(wash_states[(origin, "intact")], wash_states[(origin, "diag_ablated")])
        div_abl_end = _last_action_mismatch_rate(end_states[(origin, "intact")], end_states[(origin, "diag_ablated")])
        div_flp_wash = _last_action_mismatch_rate(wash_states[(origin, "intact")], wash_states[(origin, "diag_flipped")])
        div_flp_end = _last_action_mismatch_rate(end_states[(origin, "intact")], end_states[(origin, "diag_flipped")])

        abl_edit = edit_by_key[(origin, "diag_ablated")]
        flp_edit = edit_by_key[(origin, "diag_flipped")]
        per_origin.append({
            "origin": origin,
            "fork_tick": fork_tick,
            "washout_tick": wash_tick,
            "end_tick": end_tick,
            "fork_living_slots": abl_edit["living_slots"],
            "fork_diag_nonzero_slots": abl_edit["diag_nonzero_slots_before"],
            "fork_diag_pos_edges": abl_edit["diag_pos_edges_before"],
            "fork_diag_neg_edges": abl_edit["diag_neg_edges_before"],
            "fork_alleles_zeroed": abl_edit["alleles_modified"],
            "fork_alleles_flipped": flp_edit["alleles_modified"],
            "intact_equals_sham": True,
            "arms": arms_pf,
            "divergence_diag_ablated": {
                "digest_diverged_washout": wash_states[(origin, "intact")] != wash_states[(origin, "diag_ablated")],
                "digest_diverged_end": end_states[(origin, "intact")] != end_states[(origin, "diag_ablated")],
                "action_mix_l1": _action_mix_l1(arms_pf["intact"], arms_pf["diag_ablated"]),
                "washout_last_action": div_abl_wash,
                "end_last_action": div_abl_end,
            },
            "divergence_diag_flipped": {
                "digest_diverged_washout": wash_states[(origin, "intact")] != wash_states[(origin, "diag_flipped")],
                "digest_diverged_end": end_states[(origin, "intact")] != end_states[(origin, "diag_flipped")],
                "action_mix_l1": _action_mix_l1(arms_pf["intact"], arms_pf["diag_flipped"]),
                "washout_last_action": div_flp_wash,
                "end_last_action": div_flp_end,
            },
        })

    def _contrast(other: str, seed_offset: int) -> dict[str, Any]:
        div_key = "divergence_diag_ablated" if other == "diag_ablated" else "divergence_diag_flipped"
        metrics = {
            "survived": [float(int(r["arms"]["intact"]["survived"]) - int(r["arms"][other]["survived"])) for r in per_origin],
            "post_fork_ticks": [float(r["arms"]["intact"]["post_fork_ticks"] - r["arms"][other]["post_fork_ticks"]) for r in per_origin],
            "post_fork_births": [float(r["arms"]["intact"]["post_fork_births"] - r["arms"][other]["post_fork_births"]) for r in per_origin],
            "post_fork_net_energy": [float(r["arms"]["intact"]["post_fork_net_energy"] - r["arms"][other]["post_fork_net_energy"]) for r in per_origin],
            "post_fork_spoiled_gather_rate": [
                r["arms"]["intact"]["post_fork_spoiled_gather_rate"] - r["arms"][other]["post_fork_spoiled_gather_rate"]
                for r in per_origin
            ],
            "post_fork_good_gather_rate": [
                r["arms"]["intact"]["post_fork_good_gather_rate"] - r["arms"][other]["post_fork_good_gather_rate"]
                for r in per_origin
            ],
            "post_fork_lag7_action_delta": [
                float(r["arms"]["intact"]["post_fork_lag7_action_delta"] - r["arms"][other]["post_fork_lag7_action_delta"])
                for r in per_origin
            ],
            "action_mix_l1": [r[div_key]["action_mix_l1"] for r in per_origin],
            "washout_action_mismatch_rate": [r[div_key]["washout_last_action"]["action_mismatch_rate"] for r in per_origin],
            "end_action_mismatch_rate": [r[div_key]["end_last_action"]["action_mismatch_rate"] for r in per_origin],
        }
        return {
            "n_forked": len(per_origin),
            "digest_diverged_washout_count": sum(1 for r in per_origin if r[div_key]["digest_diverged_washout"]),
            "digest_diverged_end_count": sum(1 for r in per_origin if r[div_key]["digest_diverged_end"]),
            "intact_survived": _cp_rate(sum(1 for r in per_origin if r["arms"]["intact"]["survived"]), len(per_origin)),
            "other_survived": _cp_rate(sum(1 for r in per_origin if r["arms"][other]["survived"]), len(per_origin)),
            "arm_means": {
                "intact": {
                    k: sum(float(r["arms"]["intact"][k]) for r in per_origin) / len(per_origin)
                    for k in ("post_fork_ticks", "post_fork_births", "post_fork_net_energy",
                              "post_fork_spoiled_gather_rate", "post_fork_good_gather_rate",
                              "post_fork_lag7_action_delta", "post_washout_lag7_action_delta",
                              "diag_nonzero_agents_end", "post_fork_diag_copies")
                },
                other: {
                    k: sum(float(r["arms"][other][k]) for r in per_origin) / len(per_origin)
                    for k in ("post_fork_ticks", "post_fork_births", "post_fork_net_energy",
                              "post_fork_spoiled_gather_rate", "post_fork_good_gather_rate",
                              "post_fork_lag7_action_delta", "post_washout_lag7_action_delta",
                              "diag_nonzero_agents_end", "post_fork_diag_copies")
                },
            },
            "paired_intact_minus_other": {
                k: paired_summary(vals, seed=DEFAULT_BOOTSTRAP_SEED + seed_offset + idx)
                for idx, (k, vals) in enumerate(metrics.items())
            },
        }

    # Explicit counterexamples: where ablation helped or produced zero effect.
    abl_helped_survival = [
        r["origin"] for r in per_origin
        if r["arms"]["diag_ablated"]["survived"] and not r["arms"]["intact"]["survived"]
    ]
    abl_helped_energy = sorted(
        (
            {
                "origin": r["origin"],
                "delta_net_energy_intact_minus_ablated": r["arms"]["intact"]["post_fork_net_energy"] - r["arms"]["diag_ablated"]["post_fork_net_energy"],
                "delta_ticks_intact_minus_ablated": r["arms"]["intact"]["post_fork_ticks"] - r["arms"]["diag_ablated"]["post_fork_ticks"],
                "delta_births_intact_minus_ablated": r["arms"]["intact"]["post_fork_births"] - r["arms"]["diag_ablated"]["post_fork_births"],
                "delta_survived": int(r["arms"]["intact"]["survived"]) - int(r["arms"]["diag_ablated"]["survived"]),
                "fork_diag_pos_edges": r["fork_diag_pos_edges"],
                "fork_diag_neg_edges": r["fork_diag_neg_edges"],
            }
            for r in per_origin
            if r["arms"]["diag_ablated"]["post_fork_net_energy"] > r["arms"]["intact"]["post_fork_net_energy"]
        ),
        key=lambda x: x["delta_net_energy_intact_minus_ablated"],
    )
    abl_helped_ticks = [
        r["origin"] for r in per_origin
        if r["arms"]["diag_ablated"]["post_fork_ticks"] > r["arms"]["intact"]["post_fork_ticks"]
    ]
    abl_helped_births = [
        r["origin"] for r in per_origin
        if r["arms"]["diag_ablated"]["post_fork_births"] > r["arms"]["intact"]["post_fork_births"]
    ]
    abl_zero_digest = [
        r["origin"] for r in per_origin
        if not r["divergence_diag_ablated"]["digest_diverged_end"]
    ]
    abl_zero_outcome = [
        r["origin"] for r in per_origin
        if (
            r["arms"]["intact"]["post_fork_ticks"] == r["arms"]["diag_ablated"]["post_fork_ticks"]
            and r["arms"]["intact"]["post_fork_births"] == r["arms"]["diag_ablated"]["post_fork_births"]
            and r["arms"]["intact"]["post_fork_net_energy"] == r["arms"]["diag_ablated"]["post_fork_net_energy"]
        )
    ]
    flp_helped_energy = [
        r["origin"] for r in per_origin
        if r["arms"]["diag_flipped"]["post_fork_net_energy"] > r["arms"]["intact"]["post_fork_net_energy"]
    ]
    flp_helped_survival = [
        r["origin"] for r in per_origin
        if r["arms"]["diag_flipped"]["survived"] and not r["arms"]["intact"]["survived"]
    ]

    return {
        "fork_tick": fork_tick,
        "washout_tick": wash_tick,
        "end_tick": end_tick,
        "post_fork_ticks": post_fork_ticks,
        "freeze_mutations": freeze_mutations,
        "n_forked": len(per_origin),
        "intact_equals_sham_all": all_sham_exact,
        "max_frozen_mutation_delta": max_frozen_mut_delta,
        "max_ablated_diag_nonzero_end": max_ablated_diag_end,
        "max_ablated_post_washout_lag7": max_ablated_post_wash_lag7,
        "summary_intact_minus_ablated": _contrast("diag_ablated", 100),
        "summary_intact_minus_flipped": _contrast("diag_flipped", 200),
        "counterexamples": {
            "ablated_helped_survival_count": len(abl_helped_survival),
            "ablated_helped_survival_origins": abl_helped_survival,
            "ablated_helped_ticks_count": len(abl_helped_ticks),
            "ablated_helped_ticks_origins": abl_helped_ticks[:32],
            "ablated_helped_births_count": len(abl_helped_births),
            "ablated_helped_births_origins": abl_helped_births[:32],
            "ablated_helped_energy_count": len(abl_helped_energy),
            "ablated_helped_energy_top20": abl_helped_energy[:20],
            "ablated_zero_digest_count": len(abl_zero_digest),
            "ablated_zero_digest_origins": abl_zero_digest,
            "ablated_zero_outcome_count": len(abl_zero_outcome),
            "ablated_zero_outcome_origins": abl_zero_outcome[:32],
            "flipped_helped_survival_count": len(flp_helped_survival),
            "flipped_helped_survival_origins": flp_helped_survival[:32],
            "flipped_helped_energy_count": len(flp_helped_energy),
            "flipped_helped_energy_origins": flp_helped_energy[:32],
        },
        "per_origin_results": per_origin,
        "_end_states_digests": {f"{o}:{a}": end_states[(o, a)] for o in origins for a in INTERVENTION_ARMS},
    }


def _summarize_horizon(
    origins: list[int],
    m_false: dict[int, dict[int, dict[str, Any]]],
    m_true: dict[int, dict[int, dict[str, Any]]],
    tick: int,
    *,
    n_boot: int,
    seed_offset: int,
) -> dict[str, Any]:
    n = len(origins)
    pair_keys = (
        "survived", "physical_ticks", "births", "net_energy",
        "good_gather_rate", "spoiled_gather_rate", "max_gen_depth",
        "growth_eligible", "controller_mutations",
        "diag_copies", "diag_nonzero_agents", "diag_pos_edges", "diag_neg_edges",
        "lag7_probes", "lag7_hidden_delta", "lag7_score_delta", "lag7_action_delta",
    )

    def _arm_stats(mmap: dict[int, dict[int, dict[str, Any]]], sc_flag: bool) -> dict[str, Any]:
        rows = [mmap[o][tick] for o in origins]
        surv = sum(1 for r in rows if not r["extinct"])
        return {
            "self_connections": sc_flag,
            "n_origins": n,
            "survived": _cp_rate(surv, n),
            "origins_with_diag_nonzero": sum(1 for r in rows if r["diag_nonzero_agents"] > 0),
            "origins_with_lag7_hidden_delta": sum(1 for r in rows if r["lag7_hidden_delta"] > 0),
            "origins_with_lag7_action_delta": sum(1 for r in rows if r["lag7_action_delta"] > 0),
            "means": {
                k: sum((0.0 if r["extinct"] else 1.0) if k == "survived" else float(r[k]) for r in rows) / n
                for k in pair_keys
            },
            "totals": {
                k: sum(int(r[k]) for r in rows)
                for k in (
                    "births", "deaths", "growth_eligible", "diag_copies",
                    "diag_nonzero_agents", "diag_pos_edges", "diag_neg_edges",
                    "lag7_probes", "lag7_hidden_delta", "lag7_score_delta", "lag7_action_delta",
                    "good_gathers", "bad_gathers", "empty_gathers", "gathers",
                    "controller_mutations", "native_mutations",
                )
            },
        }

    def _val(r: dict[str, Any], k: str) -> float:
        return (0.0 if r["extinct"] else 1.0) if k == "survived" else float(r[k])

    paired = {
        k: paired_summary(
            [_val(m_true[o][tick], k) - _val(m_false[o][tick], k) for o in origins],
            n_boot=n_boot,
            seed=DEFAULT_BOOTSTRAP_SEED + seed_offset + idx,
        )
        for idx, k in enumerate(pair_keys)
    }
    return {
        "tick": tick,
        "self_connections_false": _arm_stats(m_false, False),
        "self_connections_true": _arm_stats(m_true, True),
        "paired_true_minus_false": paired,
    }


def _assign_origin_strata(
    origins: list[int],
    mmap: dict[int, dict[int, dict[str, Any]]],
    terminal_tick: int,
) -> dict[int, str]:
    """Classify origins across surviving (top/ordinary/low_ranked) and extinct strata."""
    surviving = sorted(
        (o for o in origins if not mmap[o][terminal_tick]["extinct"]),
        key=lambda o: (-mmap[o][terminal_tick]["net_energy"], o),
    )
    strata: dict[int, str] = {o: "extinct" for o in origins if mmap[o][terminal_tick]["extinct"]}
    n_s = len(surviving)
    if n_s == 0:
        return strata
    q_hi = max(1, n_s // 4)
    q_lo = max(1, n_s // 4)
    for idx, o in enumerate(surviving):
        if idx < q_hi:
            strata[o] = "surviving_top"
        elif idx >= n_s - q_lo:
            strata[o] = "low_ranked"
        else:
            strata[o] = "ordinary"
    return strata


def _build_trajectories(
    origins: list[int],
    protected_set: set[int],
    sample_horizons: list[int],
    m_false: dict[int, dict[int, dict[str, Any]]],
    m_true: dict[int, dict[int, dict[str, Any]]],
) -> list[dict[str, Any]]:
    terminal = sample_horizons[-1]
    st_false = _assign_origin_strata(origins, m_false, terminal)
    st_true = _assign_origin_strata(origins, m_true, terminal)
    compact_keys = (
        "alive", "extinct", "physical_ticks", "births", "deaths", "net_energy",
        "good_gathers", "bad_gathers", "empty_gathers", "good_gather_rate",
        "spoiled_gather_rate", "max_gen_depth", "living_descendants",
        "controller_mutations", "growth_eligible", "diag_copies",
        "diag_nonzero_agents", "diag_pos_edges", "diag_neg_edges",
        "lag7_probes", "lag7_hidden_delta", "lag7_score_delta", "lag7_action_delta",
        "row_width_histogram",
    )
    out: list[dict[str, Any]] = []
    for o in origins:
        first_diag = None
        for t in sample_horizons:
            if m_true[o][t]["diag_nonzero_agents"] > 0:
                first_diag = t
                break
        peak_d_false = max(m_false[o][t]["max_gen_depth"] for t in sample_horizons)
        peak_d_true = max(m_true[o][t]["max_gen_depth"] for t in sample_horizons)
        out.append({
            "origin": o,
            "protected": o in protected_set,
            "first_diag_horizon_true": first_diag,
            "peak_max_gen_depth_false": peak_d_false,
            "peak_max_gen_depth_true": peak_d_true,
            "stratum_false": st_false[o],
            "stratum_true": st_true[o],
            "extinct_terminal_false": m_false[o][terminal]["extinct"],
            "extinct_terminal_true": m_true[o][terminal]["extinct"],
            "false": {str(t): {k: m_false[o][t][k] for k in compact_keys} for t in sample_horizons},
            "true": {str(t): {k: m_true[o][t][k] for k in compact_keys} for t in sample_horizons},
        })
    return out


# ---------------------------------------------------------------------------
# Full CPU == CUDA parity checks (panel + 4-arm ablation continuation)
# ---------------------------------------------------------------------------

def verify_panel_and_ablation_parity(
    *,
    origins: list[int],
    parity_origins: int = 2,
    pre_fork_ticks: int = 128,
    post_fork_ticks: int = 32,
    field_seed: int = pilot.DEFAULT_FIELD_SEED,
    schedule_seed: int = pilot.DEFAULT_SCHEDULE_SEED,
    ecology: dict[str, Any] | None = None,
    schedule: dict[str, Any] | None = None,
    cuda_lib: Any | None = None,
    cpu_lib: Any | None = None,
) -> dict[str, Any]:
    """Verify exact CPU == CUDA bit-for-bit parity for panel runs and all 4 ablation arms."""
    eco_cfg = dict(pilot.DEFAULT_ECOLOGY)
    if ecology:
        eco_cfg.update(ecology)
    sched_cfg = dict(pilot.DEFAULT_SCHEDULE)
    if schedule:
        sched_cfg.update(schedule)
    sub_origins = origins[:parity_origins]
    horizon = pre_fork_ticks + post_fork_ticks
    source = cp.source_sha256()

    def _run_with_libs(c_lib: Any, g_lib: Any) -> dict[str, Any]:
        timing_c = dict(setup=0.0, upload=0.0, execution=0.0, download=0.0, verification=0.0)
        timing_g = dict(setup=0.0, upload=0.0, execution=0.0, download=0.0, verification=0.0)
        panel_out: dict[str, Any] = {}
        ckpts_true_cuda: dict[int, bytes] = {}
        ckpts_true_cpu: dict[int, bytes] = {}
        for sc_flag in (False, True):
            key = "self_connections_true" if sc_flag else "self_connections_false"
            req_g = cp.make_request(
                origins=sub_origins, horizon_ticks=horizon, arms=["active"], rows=6, init_rows=2,
                field_seed=field_seed, schedule_seed=schedule_seed, schedule=sched_cfg, ecology=eco_cfg,
                self_connections=sc_flag, input_mode="native_energy", growth_mode="silent_copy",
                batch_width=len(sub_origins), dispatch_ticks=min(64, pre_fork_ticks),
                backend="cuda", workers=1, sample_horizons=[0, pre_fork_ticks, horizon], sample_size=0,
            )
            req_c = dict(req_g, backend="cpu")
            mg, _sg, cg = _run_staged_panel(
                g_lib, req_g, source=source, sample_horizons=[0, pre_fork_ticks, horizon],
                capture_ckpt_ticks={pre_fork_ticks} if sc_flag else set(),
                default_sample_size=0, timing=timing_g,
            )
            mc, _sc, cc = _run_staged_panel(
                c_lib, req_c, source=source, sample_horizons=[0, pre_fork_ticks, horizon],
                capture_ckpt_ticks={pre_fork_ticks} if sc_flag else set(),
                default_sample_size=0, timing=timing_c,
            )
            for o in sub_origins:
                for t in (0, pre_fork_ticks, horizon):
                    if mg[o][t]["digest"] != mc[o][t]["digest"]:
                        raise ValueError(f"CPU!=CUDA panel mismatch {key} o={o} t={t}")
            if sc_flag:
                for o in sub_origins:
                    if cg[(o, pre_fork_ticks)] != cc[(o, pre_fork_ticks)]:
                        raise ValueError(f"CPU!=CUDA checkpoint mismatch o={o} t={pre_fork_ticks}")
                ckpts_true_cuda = {o: cg[(o, pre_fork_ticks)] for o in sub_origins}
                ckpts_true_cpu = {o: cc[(o, pre_fork_ticks)] for o in sub_origins}
            panel_out[key] = {
                "checked": True,
                "exact_parity": True,
                "origins": sub_origins,
                "ticks": horizon,
                "terminal_digests": {str(o): mg[o][horizon]["digest"] for o in sub_origins},
            }

        # Select surviving origins (if none have diag>0 yet, still verify all 4 arms run identically).
        req_fork_g = cp.make_request(
            origins=sub_origins, horizon_ticks=horizon, arms=["active"], rows=6, init_rows=2,
            field_seed=field_seed, schedule_seed=schedule_seed, schedule=sched_cfg, ecology=eco_cfg,
            self_connections=True, input_mode="native_energy", growth_mode="silent_copy",
            batch_width=len(sub_origins) * 4, dispatch_ticks=min(32, post_fork_ticks),
            backend="cuda", workers=1, sample_horizons=[0, horizon], sample_size=0,
        )
        req_fork_c = dict(req_fork_g, backend="cpu")
        abl_g = _run_fork_continuation_batch(
            g_lib, req_fork_g, source=source, fork_ckpts=ckpts_true_cuda,
            fork_tick=pre_fork_ticks, post_fork_ticks=post_fork_ticks,
            washout_ticks=min(DEFAULT_WASHOUT_TICKS, post_fork_ticks),
            freeze_mutations=True, timing=timing_g,
        )
        abl_c = _run_fork_continuation_batch(
            c_lib, req_fork_c, source=source, fork_ckpts=ckpts_true_cpu,
            fork_tick=pre_fork_ticks, post_fork_ticks=post_fork_ticks,
            washout_ticks=min(DEFAULT_WASHOUT_TICKS, post_fork_ticks),
            freeze_mutations=True, timing=timing_c,
        )
        for key, st_g in abl_g["_end_states_digests"].items():
            st_c = abl_c["_end_states_digests"][key]
            if st_g != st_c:
                o_s, arm_s = key.split(":")
                cp.compare_states(st_c, st_g, horizon, label=f"ablation_parity_{o_s}_{arm_s}")
        return {
            "panel": panel_out,
            "ablation_frozen_4arm": {
                "checked": True,
                "exact_parity": True,
                "intact_equals_sham_all": abl_g["intact_equals_sham_all"] and abl_c["intact_equals_sham_all"],
                "origins": sub_origins,
                "fork_tick": pre_fork_ticks,
                "post_fork_ticks": post_fork_ticks,
                "arms": list(INTERVENTION_ARMS),
                "max_frozen_mutation_delta": abl_g["max_frozen_mutation_delta"],
                "fork_diag_nonzero_slots": [r["fork_diag_nonzero_slots"] for r in abl_g["per_origin_results"]],
                "fork_alleles_zeroed": [r["fork_alleles_zeroed"] for r in abl_g["per_origin_results"]],
                "fork_alleles_flipped": [r["fork_alleles_flipped"] for r in abl_g["per_origin_results"]],
                "ablated_diverged_end_count": abl_g["summary_intact_minus_ablated"]["digest_diverged_end_count"],
                "flipped_diverged_end_count": abl_g["summary_intact_minus_flipped"]["digest_diverged_end_count"],
                "end_digests": {
                    f"{o}:{a}": sha256(abl_g["_end_states_digests"][f"{o}:{a}"]).hexdigest()
                    for o in sub_origins for a in INTERVENTION_ARMS
                },
            },
        }

    if cpu_lib is not None and cuda_lib is not None:
        return _run_with_libs(cpu_lib, cuda_lib)
    with sr._compiled_session(False) as (c_lib, _cs, _ct), \
            sr._compiled_session(True) as (g_lib, _gs, _gt):
        return _run_with_libs(c_lib, g_lib)


# ---------------------------------------------------------------------------
# Full 1,024-origin study + extended 8,192-tick subset + causal ablation
# ---------------------------------------------------------------------------

def run_1024_and_causality_study(
    *,
    n_origins: int = DEFAULT_N_ORIGINS,
    origin_base: int = DEFAULT_ORIGIN_BASE,
    origin_stride: int = DEFAULT_ORIGIN_STRIDE,
    horizon_ticks: int = DEFAULT_HORIZON,
    sample_horizons: tuple[int, ...] = DEFAULT_SAMPLE_HORIZONS,
    extended_n_origins: int = DEFAULT_EXTENDED_ORIGINS,
    extended_horizon_ticks: int = DEFAULT_EXTENDED_HORIZON,
    extended_sample_horizons: tuple[int, ...] = DEFAULT_EXTENDED_SAMPLE_HORIZONS,
    post_fork_ticks: int = DEFAULT_POST_FORK_TICKS,
    recovery_n_origins: int = DEFAULT_RECOVERY_ORIGINS,
    batch_width: int = 256,
    dispatch_ticks: int = 64,
    backend: str = "cuda",
    workers: int = 1,
    n_boot: int = DEFAULT_BOOTSTRAP_REPS,
    field_seed: int = pilot.DEFAULT_FIELD_SEED,
    schedule_seed: int = pilot.DEFAULT_SCHEDULE_SEED,
    ecology: dict[str, Any] | None = None,
    schedule: dict[str, Any] | None = None,
    verify_parity: bool = True,
    handoff_out: Path | None = None,
) -> dict[str, Any]:
    """Execute Steps 1 and 3 and optionally write the sibling handoff JSON."""
    t_wall0 = time.perf_counter()
    origins = build_fresh_origins(n_origins, origin_base=origin_base, origin_stride=origin_stride)
    eco_cfg = dict(pilot.DEFAULT_ECOLOGY)
    if ecology:
        eco_cfg.update(ecology)
    sched_cfg = dict(pilot.DEFAULT_SCHEDULE)
    if schedule:
        sched_cfg.update(schedule)

    n_protected = max(1, int(round(DEFAULT_PROTECTED_FRACTION * n_origins)))
    protected_origins = select_random_subset(
        origins, n_protected, seed=DEFAULT_PREREG_SEED, tag="protected",
    )
    protected_set = set(protected_origins)
    protected_sha = cp.canonical_digest(protected_origins)

    ext_n = min(extended_n_origins, len(protected_origins))
    extended_origins = sorted(protected_origins[:ext_n])

    source = cp.source_sha256()
    cuda = backend == "cuda"
    timing = dict(compilation=0.0, setup=0.0, upload=0.0, execution=0.0,
                  download=0.0, sampling=0.0, verification=0.0)
    sample_horizons_list = list(sample_horizons)
    ext_horizons_list = list(extended_sample_horizons)
    candidate_fork_ticks = sorted({t for t in (1024, 2048) if t in sample_horizons_list and t + post_fork_ticks <= horizon_ticks})
    if not candidate_fork_ticks:
        candidate_fork_ticks = [t for t in sample_horizons_list if 0 < t <= horizon_ticks - post_fork_ticks][-1:]

    # Sample up to 2 descendants per protected origin at every horizon, and 2 at terminal/last-living elsewhere.
    sample_size_by_origin = {o: (2 if o in protected_set else 2) for o in origins}

    with sr._compiled_session(cuda, timeout=600.0) as (lib, build_sha, temp_build_dir):
        timing["compilation"] = time.perf_counter() - t_wall0

        # 1. Main 1,024-origin paired cohort (False then True).
        req_false = cp.make_request(
            origins=origins, horizon_ticks=horizon_ticks, arms=["active"], rows=6, init_rows=2,
            field_seed=field_seed, schedule_seed=schedule_seed, schedule=sched_cfg, ecology=eco_cfg,
            self_connections=False, input_mode="native_energy", growth_mode="silent_copy",
            batch_width=min(batch_width, n_origins), dispatch_ticks=min(dispatch_ticks, horizon_ticks),
            backend=backend, workers=workers, sample_horizons=sample_horizons_list, sample_size=2,
        )
        req_true = dict(req_false, self_connections=True)
        cp.validate_request(req_false)
        cp.validate_request(req_true)

        t_f0 = time.perf_counter()
        m_false, s_false, _ = _run_staged_panel(
            lib, req_false, source=source, sample_horizons=sample_horizons_list,
            capture_ckpt_ticks=set(), sample_size_by_origin=sample_size_by_origin,
            default_sample_size=2, timing=timing,
        )
        main_false_s = time.perf_counter() - t_f0
        print(f"[stage] main_false done in {main_false_s:.2f}s", file=sys.stderr, flush=True)

        t_t0 = time.perf_counter()
        m_true, s_true, ckpts_true = _run_staged_panel(
            lib, req_true, source=source, sample_horizons=sample_horizons_list,
            capture_ckpt_ticks=set(candidate_fork_ticks), sample_size_by_origin=sample_size_by_origin,
            default_sample_size=2, timing=timing,
        )
        main_true_s = time.perf_counter() - t_t0
        print(f"[stage] main_true done in {main_true_s:.2f}s", file=sys.stderr, flush=True)

        # 2. Extended-horizon 128-origin x 8,192-tick paired subset.
        ext_false_m: dict[int, dict[int, dict[str, Any]]] = {}
        ext_true_m: dict[int, dict[int, dict[str, Any]]] = {}
        ext_false_s: dict[int, dict[int, dict[str, Any]]] = {}
        ext_true_s: dict[int, dict[int, dict[str, Any]]] = {}
        ext_wall_s = 0.0
        if ext_n > 0 and extended_horizon_ticks > 0:
            t_e0 = time.perf_counter()
            req_ext_f = cp.make_request(
                origins=extended_origins, horizon_ticks=extended_horizon_ticks, arms=["active"],
                rows=6, init_rows=2, field_seed=field_seed, schedule_seed=schedule_seed,
                schedule=sched_cfg, ecology=eco_cfg, self_connections=False,
                input_mode="native_energy", growth_mode="silent_copy",
                batch_width=min(batch_width, ext_n),
                dispatch_ticks=min(dispatch_ticks, extended_horizon_ticks),
                backend=backend, workers=workers, sample_horizons=ext_horizons_list, sample_size=2,
            )
            req_ext_t = dict(req_ext_f, self_connections=True)
            ext_false_m, ext_false_s, _ = _run_staged_panel(
                lib, req_ext_f, source=source, sample_horizons=ext_horizons_list,
                capture_ckpt_ticks=set(), default_sample_size=2, timing=timing,
            )
            ext_true_m, ext_true_s, _ = _run_staged_panel(
                lib, req_ext_t, source=source, sample_horizons=ext_horizons_list,
                capture_ckpt_ticks=set(), default_sample_size=2, timing=timing,
            )
            ext_wall_s = time.perf_counter() - t_e0
            print(f"[stage] extended_8192 done in {ext_wall_s:.2f}s", file=sys.stderr, flush=True)

        # Confirm exact consistency at overlapping ticks between main 1,024 and extended 8,192.
        ext_consistency_ok = True
        for o in extended_origins:
            for t in set(sample_horizons_list) & set(ext_horizons_list):
                if t == 0:
                    continue
                # Config.horizon_ticks differs (4096 vs 8192) in Overlay config bytes, so
                # compare exact physical trajectories, alive counts, births, energy, and diag stats!
                for mf_a, mf_b in ((m_false[o][t], ext_false_m[o][t]), (m_true[o][t], ext_true_m[o][t])):
                    for chk_k in ("alive", "births", "deaths", "net_energy", "good_gathers", "bad_gathers",
                                  "diag_copies", "diag_nonzero_agents", "lag7_action_delta"):
                        if mf_a[chk_k] != mf_b[chk_k]:
                            ext_consistency_ok = False
                            raise ValueError(f"extended 8192 diverged from main at o={o} t={t} field={chk_k}")

        # 3. Choose richer surviving diag-carrying fork horizon transparently (tie -> higher tick).
        candidate_fork_counts: dict[str, dict[str, int]] = {}
        best_fork_tick = candidate_fork_ticks[0]
        best_count = -1
        for ft in candidate_fork_ticks:
            alive_ft = sum(1 for o in origins if not m_true[o][ft]["extinct"])
            diag_ft = sum(
                1 for o in origins
                if (not m_true[o][ft]["extinct"]) and m_true[o][ft]["diag_nonzero_agents"] > 0
            )
            candidate_fork_counts[str(ft)] = {
                "alive_origins": alive_ft,
                "alive_diag_nonzero_origins": diag_ft,
            }
            if diag_ft >= best_count:
                best_count = diag_ft
                best_fork_tick = ft

        fork_ckpts = {
            o: ckpts_true[(o, best_fork_tick)]
            for o in origins
            if (not m_true[o][best_fork_tick]["extinct"]) and m_true[o][best_fork_tick]["diag_nonzero_agents"] > 0
        }
        # Free unused checkpoint blobs immediately.
        ckpts_true.clear()

        t_a0 = time.perf_counter()
        causal_frozen = _run_fork_continuation_batch(
            lib, req_true, source=source, fork_ckpts=fork_ckpts,
            fork_tick=best_fork_tick, post_fork_ticks=post_fork_ticks,
            washout_ticks=DEFAULT_WASHOUT_TICKS, freeze_mutations=True, timing=timing,
        )
        causal_frozen.pop("_end_states_digests", None)

        # Optional 64-origin mutation-on recovery check.
        recovery_res: dict[str, Any] | None = None
        rec_n = min(recovery_n_origins, len(fork_ckpts))
        if rec_n > 0:
            rec_origins = select_random_subset(
                sorted(fork_ckpts), rec_n, seed=DEFAULT_PREREG_SEED + 7, tag="recovery",
            )
            rec_ckpts = {o: fork_ckpts[o] for o in rec_origins}
            recovery_res = _run_fork_continuation_batch(
                lib, req_true, source=source, fork_ckpts=rec_ckpts,
                fork_tick=best_fork_tick, post_fork_ticks=post_fork_ticks,
                washout_ticks=DEFAULT_WASHOUT_TICKS, freeze_mutations=False, timing=timing,
            )
            recovery_res.pop("_end_states_digests", None)
            recovery_res["selected_origins_sha256"] = cp.canonical_digest(rec_origins)
            recovery_res["re_evolved_diag_origins_under_ablated"] = sum(
                1 for r in recovery_res["per_origin_results"]
                if r["arms"]["diag_ablated"]["diag_nonzero_agents_end"] > 0
            )
        causal_wall_s = time.perf_counter() - t_a0
        print(f"[stage] causal_ablation (fork={best_fork_tick}, n={len(fork_ckpts)}) done in {causal_wall_s:.2f}s", file=sys.stderr, flush=True)
        fork_ckpts.clear()

        # 4. Exact CPU == CUDA parity check (pick origins carrying nonzero diag at t=256 when available).
        parity_checks: dict[str, Any] = {"checked": False}
        if verify_parity and cuda:
            parity_tick = 256 if 256 in sample_horizons_list else min(128, horizon_ticks // 2)
            diag_candidates = [
                o for o in origins
                if parity_tick in m_true[o]
                and (not m_true[o][parity_tick]["extinct"])
                and m_true[o][parity_tick]["diag_nonzero_agents"] > 0
            ]
            p_origins = diag_candidates[:2] if len(diag_candidates) >= 2 else origins[:2]
            with sr._compiled_session(False, timeout=180.0) as (cpu_lib, _cs, _ct):
                parity_checks = verify_panel_and_ablation_parity(
                    origins=p_origins, parity_origins=len(p_origins),
                    pre_fork_ticks=parity_tick, post_fork_ticks=32,
                    field_seed=field_seed, schedule_seed=schedule_seed,
                    ecology=eco_cfg, schedule=sched_cfg, cuda_lib=lib, cpu_lib=cpu_lib,
                )

    # Confirm strict zero-diagonal invariant on self_connections=False across ALL 1,024 origins.
    for o in origins:
        for t in sample_horizons_list:
            mf = m_false[o][t]
            if (mf["diag_nonzero_agents"] != 0 or mf["diag_copies"] != 0
                    or mf["lag7_hidden_delta"] != 0 or mf["lag7_score_delta"] != 0
                    or mf["lag7_action_delta"] != 0):
                raise ValueError(f"self_connections=False invariant violated at o={o} t={t}")

    # Summaries and trajectories.
    main_horizon_summaries = {
        str(t): _summarize_horizon(
            origins, m_false, m_true, t, n_boot=n_boot, seed_offset=1000 + t,
        )
        for t in sample_horizons_list
    }
    main_trajectories = _build_trajectories(
        origins, protected_set, sample_horizons_list, m_false, m_true,
    )
    ext_horizon_summaries = {
        str(t): _summarize_horizon(
            extended_origins, ext_false_m, ext_true_m, t, n_boot=n_boot, seed_offset=10000 + t,
        )
        for t in ext_horizons_list
    } if ext_n > 0 else {}
    ext_trajectories = _build_trajectories(
        extended_origins, protected_set, ext_horizons_list, ext_false_m, ext_true_m,
    ) if ext_n > 0 else []

    # Build stratified sampled_descendants for sibling EIMF + native-confidence workers.
    abl_lookup = {
        r["origin"]: {
            "fork_tick": r["fork_tick"],
            "delta_survived_intact_minus_ablated": int(r["arms"]["intact"]["survived"]) - int(r["arms"]["diag_ablated"]["survived"]),
            "delta_ticks_intact_minus_ablated": r["arms"]["intact"]["post_fork_ticks"] - r["arms"]["diag_ablated"]["post_fork_ticks"],
            "delta_births_intact_minus_ablated": r["arms"]["intact"]["post_fork_births"] - r["arms"]["diag_ablated"]["post_fork_births"],
            "delta_net_energy_intact_minus_ablated": r["arms"]["intact"]["post_fork_net_energy"] - r["arms"]["diag_ablated"]["post_fork_net_energy"],
            "delta_spoiled_rate_intact_minus_ablated": r["arms"]["intact"]["post_fork_spoiled_gather_rate"] - r["arms"]["diag_ablated"]["post_fork_spoiled_gather_rate"],
            "action_mix_l1_ablated": r["divergence_diag_ablated"]["action_mix_l1"],
            "ablated_helped_energy": r["arms"]["diag_ablated"]["post_fork_net_energy"] > r["arms"]["intact"]["post_fork_net_energy"],
            "ablated_zero_outcome": (
                r["arms"]["intact"]["post_fork_ticks"] == r["arms"]["diag_ablated"]["post_fork_ticks"]
                and r["arms"]["intact"]["post_fork_births"] == r["arms"]["diag_ablated"]["post_fork_births"]
                and r["arms"]["intact"]["post_fork_net_energy"] == r["arms"]["diag_ablated"]["post_fork_net_energy"]
            ),
        }
        for r in causal_frozen["per_origin_results"]
    }

    st_false_main = _assign_origin_strata(origins, m_false, horizon_ticks)
    st_true_main = _assign_origin_strata(origins, m_true, horizon_ticks)
    sampled_descendants: list[dict[str, Any]] = []
    seen_desc: set[tuple[str, int, bool, int, int]] = set()

    def _add_snap(
        cohort: str, origin: int, sc_flag: bool, h_ticks: int, tick: int,
        snap: dict[str, Any], o_stratum: str, ext_term: bool,
        abl_out: dict[str, Any] | None = None,
    ) -> None:
        for ag in snap["samples"]:
            key = (cohort, origin, sc_flag, tick, ag["uid"])
            if key in seen_desc:
                continue
            seen_desc.add(key)
            sampled_descendants.append(
                _compact_agent_for_handoff(
                    ag,
                    origin=origin,
                    self_connections=sc_flag,
                    horizon_ticks=h_ticks,
                    sample_tick=tick,
                    origin_stratum=o_stratum,
                    protected=(origin in protected_set),
                    extinct_at_terminal=ext_term,
                    alive_at_sample=True,
                    origin_cohort=cohort,
                    ablation_outcome=abl_out,
                )
            )

    for sc_flag, mmap, smap, st_map in (
        (False, m_false, s_false, st_false_main),
        (True, m_true, s_true, st_true_main),
    ):
        for o in origins:
            ext_term = mmap[o][horizon_ticks]["extinct"]
            o_stratum = st_map[o]
            # Protected origins: include every living sampled horizon.
            if o in protected_set:
                for t in sample_horizons_list:
                    if t in smap[o]:
                        abl_o = abl_lookup.get(o) if (sc_flag and t == best_fork_tick) else None
                        _add_snap("main_4096", o, sc_flag, horizon_ticks, t, smap[o][t], o_stratum, ext_term, abl_o)
            else:
                # Non-protected origins: terminal survivor sample (if alive), else last living horizon.
                if not ext_term and horizon_ticks in smap[o]:
                    _add_snap("main_4096", o, sc_flag, horizon_ticks, horizon_ticks, smap[o][horizon_ticks], o_stratum, False)
                else:
                    living_ts = sorted(smap[o])
                    if living_ts:
                        last_t = living_ts[-1]
                        _add_snap("main_4096", o, sc_flag, horizon_ticks, last_t, smap[o][last_t], "extinct", True)
                # Always include fork-horizon samples for causally ablated True origins.
                if sc_flag and o in abl_lookup and best_fork_tick in smap[o]:
                    _add_snap("main_4096", o, True, horizon_ticks, best_fork_tick, smap[o][best_fork_tick], o_stratum, ext_term, abl_lookup[o])

    if ext_n > 0:
        st_ext_f = _assign_origin_strata(extended_origins, ext_false_m, extended_horizon_ticks)
        st_ext_t = _assign_origin_strata(extended_origins, ext_true_m, extended_horizon_ticks)
        for sc_flag, mmap, smap, st_map in (
            (False, ext_false_m, ext_false_s, st_ext_f),
            (True, ext_true_m, ext_true_s, st_ext_t),
        ):
            for o in extended_origins:
                ext_term = mmap[o][extended_horizon_ticks]["extinct"]
                living_ts = sorted(smap[o])
                if living_ts:
                    last_t = living_ts[-1]
                    _add_snap(
                        "extended_8192", o, sc_flag, extended_horizon_ticks, last_t,
                        smap[o][last_t], st_map[o], ext_term,
                    )

    if cp.source_sha256() != source:
        raise ValueError("sixrow source drift during study")
    timing["wall"] = time.perf_counter() - t_wall0

    causal_payload = {
        "fork_horizon": best_fork_tick,
        "post_fork_ticks": post_fork_ticks,
        "candidate_fork_counts": candidate_fork_counts,
        "n_forked": causal_frozen["n_forked"],
        "freeze_mutations": True,
        "intact_equals_sham_all": causal_frozen["intact_equals_sham_all"],
        "max_frozen_mutation_delta": causal_frozen["max_frozen_mutation_delta"],
        "max_ablated_diag_nonzero_end": causal_frozen["max_ablated_diag_nonzero_end"],
        "max_ablated_post_washout_lag7": causal_frozen["max_ablated_post_washout_lag7"],
        "summary_intact_minus_ablated": causal_frozen["summary_intact_minus_ablated"],
        "summary_intact_minus_flipped": causal_frozen["summary_intact_minus_flipped"],
        "counterexamples": causal_frozen["counterexamples"],
        "per_origin_results": causal_frozen["per_origin_results"],
        "mutation_on_recovery_64": recovery_res,
    }
    scientific_payload = {
        "schema_version": SCHEMA_STUDY,
        "experimental_status": "unqualified",
        "erg_commissioned": False,
        "execution_authority": False,
        "source_sha256": source,
        "input_mode": "native_energy",
        "growth_mode": "silent_copy",
        "externally_supplied_computation": False,
        "native_sensors_unchanged": True,
        "max_rows": 6,
        "init_rows": 2,
        "field_seed": field_seed,
        "schedule_seed": schedule_seed,
        "ecology": eco_cfg,
        "schedule": sched_cfg,
        "origin_base": origin_base,
        "origin_stride": origin_stride,
        "n_origins": n_origins,
        "horizon_ticks": horizon_ticks,
        "sample_horizons": sample_horizons_list,
        "protected_origins": protected_origins,
        "protected_origins_sha256": protected_sha,
        "main_horizon_summaries": main_horizon_summaries,
        "main_trajectories": main_trajectories,
        "extended_8192": {
            "origins": extended_origins,
            "n_origins": ext_n,
            "horizon_ticks": extended_horizon_ticks,
            "sample_horizons": ext_horizons_list,
            "consistent_with_main_at_overlap": ext_consistency_ok,
            "horizon_summaries": ext_horizon_summaries,
            "trajectories": ext_trajectories,
        },
        "causal_ablation": causal_payload,
        "parity_checks": parity_checks,
        "sampled_descendants_count": len(sampled_descendants),
    }
    sci_sha = cp.canonical_digest(scientific_payload)
    exec_meta = {
        "backend": backend,
        "batch_width": batch_width,
        "dispatch_ticks": dispatch_ticks,
        "workers": workers,
        "build_sha256": build_sha,
        "temp_build_dir": temp_build_dir,
        "main_false_seconds": main_false_s,
        "main_true_seconds": main_true_s,
        "extended_8192_seconds": ext_wall_s,
        "causal_ablation_seconds": causal_wall_s,
        "seconds": timing,
    }
    exec_meta_sha = cp.canonical_digest(exec_meta)

    handoff_obj = {
        "schema_version": SCHEMA_HANDOFF,
        **{k: v for k, v in scientific_payload.items() if k != "schema_version"},
        "sampled_descendants": sampled_descendants,
        "scientific_sha256": sci_sha,
        "execution_metadata": exec_meta,
        "execution_metadata_sha256": exec_meta_sha,
    }
    if handoff_out is not None:
        handoff_out.parent.mkdir(parents=True, exist_ok=True)
        handoff_out.write_text(
            json.dumps(handoff_obj, sort_keys=True, separators=(",", ":"), allow_nan=False),
            encoding="utf-8",
        )

    result = dict(scientific_payload)
    result["scientific_sha256"] = sci_sha
    result["execution_metadata"] = exec_meta
    result["execution_metadata_sha256"] = exec_meta_sha
    if handoff_out is not None:
        result["handoff_written"] = True
        result["handoff_bytes"] = handoff_out.stat().st_size
    return result


def benchmark_cuda(n_origins: int = 16, horizon_ticks: int = 4096, batch_width: int = 16) -> dict[str, Any]:
    """Quick CUDA timing probe before launching the full 1,024-origin cohort."""
    origins = build_fresh_origins(n_origins)
    req = cp.make_request(
        origins=origins, horizon_ticks=horizon_ticks, arms=["active"], rows=6, init_rows=2,
        field_seed=pilot.DEFAULT_FIELD_SEED, schedule_seed=pilot.DEFAULT_SCHEDULE_SEED,
        schedule=dict(pilot.DEFAULT_SCHEDULE), ecology=dict(pilot.DEFAULT_ECOLOGY),
        self_connections=True, input_mode="native_energy", growth_mode="silent_copy",
        batch_width=batch_width, dispatch_ticks=64, backend="cuda", workers=1,
        sample_horizons=[0, horizon_ticks], sample_size=0,
    )
    res = sr.run_sixrow_campaign(req)
    return {
        "n_origins": n_origins,
        "horizon_ticks": horizon_ticks,
        "batch_width": batch_width,
        "physical_world_ticks": res["physical_world_ticks"],
        "kernel_seconds": res["seconds"]["execution"],
        "wall_seconds": res["seconds"]["wall"],
        "world_ticks_per_second": res["world_ticks_per_second"],
        "survived": sum(1 for w in res["worlds"] if not w["extinct"]),
        "diag_nonzero_origins": sum(1 for w in res["worlds"] if w["diag_nonzero_agents"] > 0),
        "projected_1024_x2_kernel_seconds": (
            (2.0 * 1024 / n_origins) * res["seconds"]["execution"]
        ),
    }


def _cli() -> None:
    p = argparse.ArgumentParser(description="1,024-origin native 6-row self-connections & causality study")
    p.add_argument("--benchmark", action="store_true")
    p.add_argument("--origins", type=int, default=DEFAULT_N_ORIGINS)
    p.add_argument("--horizon", type=int, default=DEFAULT_HORIZON)
    p.add_argument("--extended-origins", type=int, default=DEFAULT_EXTENDED_ORIGINS)
    p.add_argument("--extended-horizon", type=int, default=DEFAULT_EXTENDED_HORIZON)
    p.add_argument("--post-fork-ticks", type=int, default=DEFAULT_POST_FORK_TICKS)
    p.add_argument("--recovery-origins", type=int, default=DEFAULT_RECOVERY_ORIGINS)
    p.add_argument("--batch-width", type=int, default=256)
    p.add_argument("--dispatch-ticks", type=int, default=64)
    p.add_argument("--backend", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--bootstrap-reps", type=int, default=DEFAULT_BOOTSTRAP_REPS)
    p.add_argument("--no-parity", action="store_true")
    p.add_argument("--handoff-out", type=Path, default=None)
    p.add_argument("--summary-out", type=Path, default=None)
    args = p.parse_args()
    if args.benchmark:
        print(json.dumps(benchmark_cuda(args.origins, args.horizon, min(args.batch_width, args.origins)), indent=2))
        return
    res = run_1024_and_causality_study(
        n_origins=args.origins,
        horizon_ticks=args.horizon,
        extended_n_origins=args.extended_origins,
        extended_horizon_ticks=args.extended_horizon,
        post_fork_ticks=args.post_fork_ticks,
        recovery_n_origins=args.recovery_origins,
        batch_width=args.batch_width,
        dispatch_ticks=args.dispatch_ticks,
        backend=args.backend,
        workers=args.workers,
        n_boot=args.bootstrap_reps,
        verify_parity=(not args.no_parity),
        handoff_out=args.handoff_out,
    )
    compact = {k: v for k, v in res.items() if k not in ("main_trajectories",)}
    compact["extended_8192"] = {
        k: v for k, v in res["extended_8192"].items() if k != "trajectories"
    }
    compact["causal_ablation"] = {
        k: v for k, v in res["causal_ablation"].items() if k != "per_origin_results"
    }
    if compact["causal_ablation"]["mutation_on_recovery_64"] is not None:
        compact["causal_ablation"]["mutation_on_recovery_64"] = {
            k: v for k, v in compact["causal_ablation"]["mutation_on_recovery_64"].items()
            if k != "per_origin_results"
        }
    text = json.dumps(compact, indent=2, sort_keys=True)
    if args.summary_out is not None:
        args.summary_out.parent.mkdir(parents=True, exist_ok=True)
        args.summary_out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    _cli()
