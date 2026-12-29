"""EIMF Step 2: Evolutionary history and motif extraction for <=6-row self-connections.

Analyzes longitudinal 1,024-origin trajectories (e.g., horizons 0..4,096 plus
extended 8,192-tick subsets), stratified sampled descendants (surviving,
ordinary, low-ranked, and extinct), and causal diagonal-ablation outcomes under
``input_mode="native_energy"`` (zero external ``cue*obs_fb`` preprocessing,
strictly ``<= 6`` computational rows).

Reuses canonical EIMF primitives without duplicating them:
- ``records`` (canonical JSON digest, fail-closed validation, sealing)
- ``yield_bounds`` (exact Clopper-Pearson binomial intervals)
- ``archive_investigator`` (exact linear recurrence fit, alternating closed-form
  reduction, rival model comparison, copy-only interventions, lineage audit,
  anomaly detection, and epistemic classification)

Determinism: ``scientific_sha256`` (aliased as ``sha256``) hashes strictly
scientific content, excluding timings and execution metadata.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import json
import math
from pathlib import Path
from random import Random
import time
from typing import Any

from . import archive_investigator as ai
from . import yield_bounds
from .records import digest, load, require, seal

SCHEMA = "eimf.selfloop-history.v1"
MAX_ROWS = 6
STATE_CLIP = 1023
GAIN = 96
ACTIONS = 7
OFFSETS = (0, 10, 22, 36, 52, 70, 90)
ACTION_NAMES = ("rest", "north", "east", "south", "west", "gather", "hold")
STRATA = ("surviving", "ordinary", "low_ranked", "extinct")
MOTIF_FAMILIES = (
    "no_rows",
    "no_diag_feedforward",
    "dormant_diag_no_io",
    "damped_1row_pos",
    "alternating_1row_neg",
    "multi_diag_same_sign_pos",
    "multi_diag_same_sign_neg",
    "multi_diag_mixed",
    "cascade_into_diag",
    "cascade_out_of_diag",
    "cascade_through_diag",
)


def _sign(value: int) -> int:
    return (value > 0) - (value < 0)


def _clip(value: int, bound: int = STATE_CLIP) -> int:
    return max(-bound, min(bound, value))


def row_length(n: int) -> int:
    return n * (n + 9)


def input_locus(i: int) -> int:
    return row_length(i)


def motor_locus(i: int, action: int) -> int:
    return row_length(i) + 2 + action


def link_locus(i: int, j: int) -> int:
    return row_length(i) + 9 + 2 * j if i >= j else row_length(j) + 10 + 2 * i


def _strand_marked(tags: list[int] | None, site: int) -> bool | None:
    if not tags or len(tags) < 3:
        return None
    word = int(tags[site >> 5])
    return bool((word >> (site & 31)) & 1)


def _strand_base(strand: list[int], size: int, site: int) -> int:
    lim = row_length(size)
    if site < lim and site < len(strand):
        return int(strand[site])
    return 0


# ---------------------------------------------------------------------------
# Exact <=6-row circuit expression, stepping, and statistics
# ---------------------------------------------------------------------------

def express_sixrow_circuit(weights: dict[str, Any]) -> dict[str, Any]:
    """Decode diploid ``<= 6``-row genes verbatim from ``sixrow_engine.hpp``."""
    require(type(weights) is dict, "sixrow_weights must be a dict")
    rows = int(weights["rows"])
    require(0 <= rows <= MAX_ROWS, f"rows={rows} outside [0, {MAX_ROWS}]")
    use_self = bool(weights.get("self_connections", False))

    strand_a = list(weights.get("strand_a") or [])
    strand_b = list(weights.get("strand_b") or [])
    size_a = int(weights.get("strand_a_size", rows if strand_a else 0))
    size_b = int(weights.get("strand_b_size", rows if strand_b else 0))
    require(0 <= size_a <= MAX_ROWS and 0 <= size_b <= MAX_ROWS, "strand size outside [0, 6]")

    if strand_a or strand_b:
        require(max(size_a, size_b) == rows, f"rows={rows} != max(size_a={size_a}, size_b={size_b})")
        width = OFFSETS[rows]
        summed = [
            _strand_base(strand_a, size_a, k) + _strand_base(strand_b, size_b, k)
            for k in range(width)
        ]
    else:
        raw_sum = list(weights.get("summed_genes") or [])
        width = OFFSETS[rows]
        require(len(raw_sum) >= width, f"summed_genes len {len(raw_sum)} < {width}")
        summed = [int(raw_sum[k]) for k in range(width)]

    sense: list[int] = []
    diag: list[int] = []
    edges: list[list[int]] = []
    out: list[list[int]] = []
    for i in range(rows):
        sense.append(_sign(summed[input_locus(i)]))
        diag_val = _sign(summed[link_locus(i, i)]) if use_self else 0
        diag.append(diag_val)
        edges.append([_sign(summed[link_locus(i, j)]) for j in range(i)])
        out.append([int(summed[motor_locus(i, a)]) for a in range(ACTIONS)])

    if "diag" in weights and weights["diag"] is not None:
        recorded_diag = [int(v) for v in weights["diag"]][:rows]
        require(recorded_diag == diag, f"diag mismatch: recorded={recorded_diag} != expressed={diag}")

    marks_a = weights.get("marks_a")
    marks_b = weights.get("marks_b")
    diag_marks: list[dict[str, Any]] = []
    for i in range(rows):
        site = link_locus(i, i)
        ma = _strand_marked(marks_a, site)
        mb = _strand_marked(marks_b, site)
        va = _strand_base(strand_a, size_a, site) if strand_a else None
        vb = _strand_base(strand_b, size_b, site) if strand_b else None
        if ma is None and mb is None:
            provenance = "unknown_no_marks"
        elif (ma and (va is None or va != 0)) or (mb and (vb is None or vb != 0)):
            provenance = "silent_copy_marked"
        elif diag[i] != 0:
            provenance = "unmarked_point_or_founder"
        else:
            provenance = "zero"
        diag_marks.append({
            "row": i,
            "diag": diag[i],
            "mark_a": ma,
            "mark_b": mb,
            "allele_a": va,
            "allele_b": vb,
            "provenance": provenance,
        })

    return {
        "rows": rows,
        "self_connections": use_self,
        "sense": sense,
        "diag": diag,
        "edges": edges,
        "out": out,
        "summed_genes": summed,
        "diag_marks": diag_marks,
    }


def apply_sixrow_net(
    circuit: dict[str, Any],
    before: list[int],
    x: int,
    *,
    diag_override: list[int] | None = None,
) -> list[int]:
    """Exact integer step matching ``duet::apply_net`` in ``sixrow_engine.hpp``."""
    rows = circuit["rows"]
    sense = circuit["sense"]
    edges = circuit["edges"]
    use_self = circuit["self_connections"]
    diag = circuit["diag"] if diag_override is None else diag_override
    after = [0] * rows
    xi = int(x)
    for i in range(rows - 1, -1, -1):
        val = int(sense[i]) * xi
        if use_self:
            val += int(before[i]) * int(diag[i])
        for j in range(i):
            val += int(before[j]) * int(edges[i][j])
        after[i] = _clip(val)
    return after


def score_sixrow_offsets(
    circuit: dict[str, Any],
    h: list[int],
    *,
    gain: int = GAIN,
) -> list[int]:
    """Exact integer readout matching ``mem::Net::scores``."""
    out = [0] * ACTIONS
    for i in range(circuit["rows"]):
        v = _sign(int(h[i])) * int(gain)
        row_w = circuit["out"][i]
        for a in range(ACTIONS):
            out[a] += v * int(row_w[a])
    return out


def classify_motif(circuit: dict[str, Any]) -> dict[str, Any]:
    """Classify a decoded ``<= 6``-row circuit around its diagonal entries."""
    rows = circuit["rows"]
    sense = circuit["sense"]
    diag = circuit["diag"]
    edges = circuit["edges"]
    out = circuit["out"]

    if rows == 0:
        return {
            "motif": "no_rows",
            "rows": 0,
            "n_diag_nonzero": 0,
            "n_diag_pos": 0,
            "n_diag_neg": 0,
            "active_diag_rows": [],
            "effective_diag_rows": [],
            "is_effective_selfloop": False,
            "has_cascade_in": False,
            "has_cascade_out": False,
            "has_input_to_diag": False,
            "has_diag_to_motor": False,
            "sign_profile": "none",
            "feedforward_depth": 0,
            "motor_structure": {
                "gather_weights": [],
                "rest_weights": [],
                "move_weights_mean": 0.0,
                "diag_gather_sum": 0,
                "diag_rest_sum": 0,
                "diag_move_mean_sum": 0.0,
                "diag_gather_minus_rest": 0,
                "diag_gather_minus_move": 0.0,
                "has_gather_rest_contrast": False,
                "has_any_motor_contrast": False,
            },
            "equation_summary": "h = []",
        }

    # Reachability from sensory inputs (along j < i DAG edges)
    from_sense = [sense[i] != 0 for i in range(rows)]
    longest = [1 if sense[i] != 0 else 0 for i in range(rows)]
    for i in range(rows):
        for j in range(i):
            if edges[i][j] != 0 and from_sense[j]:
                from_sense[i] = True
                if longest[j] + 1 > longest[i]:
                    longest[i] = longest[j] + 1

    # Reachability to motor-contrast rows (backward along j < i DAG edges)
    has_contrast = [len(set(out[i])) > 1 for i in range(rows)]
    to_motor = list(has_contrast)
    for i in range(rows - 1, -1, -1):
        if to_motor[i]:
            for j in range(i):
                if edges[i][j] != 0:
                    to_motor[j] = True

    diag_rows = [i for i in range(rows) if diag[i] != 0]
    pos_rows = [i for i in diag_rows if diag[i] > 0]
    neg_rows = [i for i in diag_rows if diag[i] < 0]
    effective_diag_rows = [i for i in diag_rows if from_sense[i] and to_motor[i]]

    if not diag_rows:
        sign_profile = "none"
    elif pos_rows and neg_rows:
        sign_profile = "mixed"
    elif pos_rows:
        sign_profile = "positive_only"
    else:
        sign_profile = "negative_only"

    has_cascade_in = any(edges[i][j] != 0 for i in diag_rows for j in range(i))
    has_cascade_out = any(edges[k][i] != 0 for i in diag_rows for k in range(i + 1, rows))
    has_input_to_diag = any(from_sense[i] for i in diag_rows)
    has_diag_to_motor = any(to_motor[i] for i in diag_rows)

    if not diag_rows:
        motif = "no_diag_feedforward"
    elif not effective_diag_rows:
        motif = "dormant_diag_no_io"
    elif has_cascade_in and has_cascade_out:
        motif = "cascade_through_diag"
    elif has_cascade_in:
        motif = "cascade_into_diag"
    elif has_cascade_out:
        motif = "cascade_out_of_diag"
    elif len(diag_rows) == 1:
        motif = "damped_1row_pos" if diag[diag_rows[0]] > 0 else "alternating_1row_neg"
    elif pos_rows and neg_rows:
        motif = "multi_diag_mixed"
    elif pos_rows:
        motif = "multi_diag_same_sign_pos"
    else:
        motif = "multi_diag_same_sign_neg"

    deepest = max((longest[i] for i in range(rows) if has_contrast[i]), default=0)

    # Motor weight summary (gather=5, rest=0, moves=1..4)
    gather_w = [out[i][5] for i in range(rows)]
    rest_w = [out[i][0] for i in range(rows)]
    move_means = [sum(out[i][1:5]) / 4.0 for i in range(rows)]
    d_gather = sum(out[i][5] for i in diag_rows)
    d_rest = sum(out[i][0] for i in diag_rows)
    d_move = sum(sum(out[i][1:5]) / 4.0 for i in diag_rows)

    eq_parts = []
    for i in range(rows):
        terms = []
        if sense[i] != 0:
            terms.append(f"{sense[i]:+d}*E(t)")
        if diag[i] != 0:
            terms.append(f"{diag[i]:+d}*h{i}(t-1)")
        for j in range(i):
            if edges[i][j] != 0:
                terms.append(f"{edges[i][j]:+d}*h{j}(t-1)")
        rhs = " ".join(terms).lstrip("+") if terms else "0"
        eq_parts.append(f"h{i}(t)=clip({rhs})")

    return {
        "motif": motif,
        "rows": rows,
        "n_diag_nonzero": len(diag_rows),
        "n_diag_pos": len(pos_rows),
        "n_diag_neg": len(neg_rows),
        "active_diag_rows": diag_rows,
        "effective_diag_rows": effective_diag_rows,
        "is_effective_selfloop": bool(effective_diag_rows),
        "has_cascade_in": has_cascade_in,
        "has_cascade_out": has_cascade_out,
        "has_input_to_diag": has_input_to_diag,
        "has_diag_to_motor": has_diag_to_motor,
        "sign_profile": sign_profile,
        "feedforward_depth": deepest,
        "motor_structure": {
            "gather_weights": gather_w,
            "rest_weights": rest_w,
            "move_weights_mean": round(sum(move_means) / rows, 6),
            "diag_gather_sum": d_gather,
            "diag_rest_sum": d_rest,
            "diag_move_mean_sum": round(d_move, 6),
            "diag_gather_minus_rest": d_gather - d_rest,
            "diag_gather_minus_move": round(d_gather - d_move, 6),
            "has_gather_rest_contrast": any(out[i][5] != out[i][0] for i in diag_rows),
            "has_any_motor_contrast": any(has_contrast),
        },
        "equation_summary": "; ".join(eq_parts),
    }


def _binom_cdf_tail(k: int, n: int) -> float:
    """Exact two-sided binomial sign test p-value for k successes in n non-tied trials."""
    if n <= 0:
        return 1.0
    m = min(k, n - k)
    num = sum(math.comb(n, i) for i in range(m + 1))
    if num == 0:
        return 0.0
    if (num << 1) >= (1 << n):
        return 1.0
    # Avoid float overflow on 2**n when n >= 1024 (including subnormal underflow to 0.0).
    shift = max(0, num.bit_length() - 53)
    exp = shift - n + 1
    if exp < -1075:
        return 0.0
    return min(1.0, math.ldexp(float(num >> shift), exp))


def exact_sign_test(deltas: list[float]) -> dict[str, Any]:
    pos = sum(1 for d in deltas if d > 0)
    neg = sum(1 for d in deltas if d < 0)
    ties = len(deltas) - pos - neg
    non_tied = pos + neg
    return {
        "n": len(deltas),
        "positive": pos,
        "negative": neg,
        "ties": ties,
        "non_tied": non_tied,
        "two_sided_p": _binom_cdf_tail(pos, non_tied),
        "pos_cp_bounds": yield_bounds.interval(pos, len(deltas)) if deltas else None,
        "pos_among_nontied_cp_bounds": yield_bounds.interval(pos, non_tied) if non_tied > 0 else None,
    }


def bootstrap_mean_ci95(
    values: list[float],
    *,
    n_boot: int = 1000,
    seed: int = 20261229,
) -> dict[str, Any]:
    """Deterministic percentile bootstrap CI95 for the mean."""
    if not values:
        return {"n": 0, "mean": None, "ci95_low": None, "ci95_high": None}
    n = len(values)
    mean_val = sum(values) / n
    if n == 1 or all(v == values[0] for v in values):
        return {"n": n, "mean": mean_val, "ci95_low": mean_val, "ci95_high": mean_val}
    rng = Random(seed)
    means = sorted(
        sum(values[rng.randrange(n)] for _ in range(n)) / n
        for _ in range(n_boot)
    )
    lo = means[max(0, int(0.025 * (n_boot - 1)))]
    hi = means[min(n_boot - 1, int(0.975 * (n_boot - 1)))]
    return {"n": n, "mean": mean_val, "ci95_low": lo, "ci95_high": hi}


def paired_summary(deltas: list[float], *, seed: int = 20261229) -> dict[str, Any]:
    boot = bootstrap_mean_ci95(deltas, seed=seed)
    sign = exact_sign_test(deltas)
    excludes_zero = (
        boot["ci95_low"] is not None
        and (boot["ci95_low"] > 0 or boot["ci95_high"] < 0)
    )
    return {
        "n": len(deltas),
        "mean_delta": boot["mean"],
        "ci95_low": boot["ci95_low"],
        "ci95_high": boot["ci95_high"],
        "ci95_excludes_zero": excludes_zero,
        "sign_test": sign,
    }


def _median_iqr(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"n": 0, "median": None, "q1": None, "q3": None, "iqr": None, "min": None, "max": None}
    s = sorted(values)
    n = len(s)
    med = s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])
    q1 = s[n // 4]
    q3 = s[(3 * n) // 4]
    return {"n": n, "median": med, "q1": q1, "q3": q3, "iqr": q3 - q1, "min": s[0], "max": s[-1]}


# ---------------------------------------------------------------------------
# Handoff normalization (accepts canonical & compact selfloop_scale outputs)
# ---------------------------------------------------------------------------

def _net_energy(row: dict[str, Any]) -> float:
    if "net_energy" in row and row["net_energy"] is not None:
        return float(row["net_energy"])
    intake = float(row.get("intake_sum", 0.0))
    moves = float(row.get("moves", 0.0))
    paid = float(row.get("paid", 0.0))
    gathers = float(row.get("gathers", 0.0))
    empty = float(row.get("empty_gathers", 0.0))
    rests = float(row.get("rests", 0.0))
    # W32: upkeep -1 on every decision, rest +1, move -movement_cost (default 1),
    # controller cost -paid, gather +/-uptake (captured in intake_sum; empty=0).
    return intake - moves - paid - (float(row.get("decisions", 0.0)) - rests)


def _spoiled_rate(row: dict[str, Any]) -> float:
    if "spoiled_gather_rate" in row and row["spoiled_gather_rate"] is not None:
        return float(row["spoiled_gather_rate"])
    good = int(row.get("good_gathers", 0))
    bad = int(row.get("bad_gathers", 0))
    denom = good + bad
    return (bad / denom) if denom > 0 else 0.0


def _assign_world_stratum(world: dict[str, Any], energy_q25: float, energy_q75: float) -> str:
    if world.get("stratum") in STRATA:
        return world["stratum"]
    if world.get("extinct", int(world.get("alive", 0)) == 0):
        return "extinct"
    ne = _net_energy(world)
    if ne <= energy_q25:
        return "low_ranked"
    if ne >= energy_q75:
        return "surviving"
    return "ordinary"


def _map_stratum(raw: str | None, *, extinct: bool = False) -> str | None:
    if raw is None:
        return None
    if raw in STRATA:
        return raw
    if raw == "surviving_top":
        return "surviving"
    if extinct:
        return "extinct"
    return None


def _extract_ablation_row(row: dict[str, Any]) -> dict[str, Any]:
    """Normalize either flat delta rows or nested ``arms.{intact,diag_ablated,diag_flipped}``."""
    out = dict(row)
    arms = row.get("arms")
    if type(arms) is dict and "intact" in arms:
        intact = arms["intact"]
        for other_key, prefix in (("diag_ablated", "intact_minus_ablated"), ("diag_flipped", "intact_minus_flipped")):
            other = arms.get(other_key)
            if type(other) is not dict:
                continue
            out.setdefault(f"{prefix}_survival", int(bool(intact.get("survived"))) - int(bool(other.get("survived"))))
            for mkey, akey in (
                ("post_fork_ticks", "post_fork_ticks"),
                ("births", "post_fork_births"),
                ("net_energy", "post_fork_net_energy"),
                ("spoiled_gather_rate", "post_fork_spoiled_gather_rate"),
            ):
                if akey in intact and akey in other:
                    out.setdefault(f"{prefix}_{mkey}", float(intact[akey]) - float(other[akey]))
    return out


def normalize_handoff(handoff: dict[str, Any]) -> dict[str, Any]:
    """Normalize a 1,024-origin handoff JSON (canonical v1 or compact) into strict internal structures."""
    require(type(handoff) is dict, "handoff must be a dict")
    if "input_mode" in handoff:
        require(
            handoff["input_mode"] == "native_energy",
            f"step 2 requires input_mode='native_energy', got {handoff['input_mode']!r}",
        )

    def _collect_worlds(raw_list: Any) -> list[dict[str, Any]]:
        if not raw_list:
            return []
        require(type(raw_list) is list, "world list must be a list")
        return list(raw_list)

    worlds_main = _collect_worlds(
        handoff.get("worlds") or handoff.get("main_worlds") or handoff.get("panel_worlds")
    )
    ext_block = handoff.get("extended_8192") if type(handoff.get("extended_8192")) is dict else {}
    worlds_ext = _collect_worlds(
        handoff.get("extended_worlds") or handoff.get("worlds_8192") or handoff.get("extended_8192_worlds")
    )
    horizon_summaries = dict(handoff.get("horizon_summaries") or handoff.get("main_horizon_summaries") or {})
    ext_summaries = dict(handoff.get("extended_horizon_summaries") or ext_block.get("horizon_summaries") or {})
    ablation_raw = handoff.get("causal_ablation") or handoff.get("ablation_results") or {}
    sampled_desc = _collect_worlds(
        handoff.get("sampled_descendants") or handoff.get("descendants")
    )

    # Pull embedded snapshots from worlds if top-level sampled_descendants omitted.
    if not sampled_desc:
        for w in worlds_main + worlds_ext:
            arm = "true" if w.get("self_connections") else "false"
            for snap in w.get("snapshots") or []:
                tick = int(snap.get("tick", w.get("physical_ticks", 0)))
                extinct = bool(snap.get("extinct", w.get("extinct", False)))
                for agent in snap.get("samples") or []:
                    sampled_desc.append({
                        "origin": int(w["origin"]),
                        "self_connections": bool(w.get("self_connections", False)),
                        "arm_label": arm,
                        "tick": tick,
                        "extinct": extinct,
                        "world_alive": int(snap.get("population_stats", {}).get("alive", w.get("alive", 0))),
                        "world_net_energy": _net_energy(w),
                        "stratum": agent.get("sample_stratum"),
                        "agent": agent,
                        "protected": bool(w.get("protected", False)),
                    })

    # Normalize trajectories per (origin, self_connections, tick)
    trajectories: dict[int, dict[bool, dict[int, dict[str, Any]]]] = defaultdict(lambda: {False: {}, True: {}})
    for entry in handoff.get("main_trajectories") or []:
        o = int(entry["origin"])
        for sc, arm_key in ((False, "false"), (True, "true")):
            tmap = entry.get(arm_key) or {}
            for tk, row in tmap.items():
                trajectories[o][sc][int(tk)] = dict(row)
    for w in worlds_main:
        o = int(w["origin"])
        sc = bool(w.get("self_connections", False))
        per_h = w.get("trajectory") or w.get("per_horizon") or []
        if type(per_h) is dict:
            for tk, row in per_h.items():
                trajectories[o][sc][int(tk)] = dict(row)
        else:
            for row in per_h:
                tk = int(row.get("tick", row.get("horizon", 0)))
                trajectories[o][sc][tk] = dict(row)
        final_t = int(w.get("horizon_ticks", w.get("physical_ticks", 0)))
        if final_t not in trajectories[o][sc]:
            trajectories[o][sc][final_t] = dict(w)

    for hkey, hval in horizon_summaries.items():
        if not str(hkey).isdigit():
            continue
        tk = int(hkey)
        for row in (hval.get("worlds") if type(hval) is dict else None) or []:
            o = int(row["origin"])
            sc = bool(row.get("self_connections", False))
            trajectories[o][sc].setdefault(tk, dict(row))

    ext_trajectories: dict[int, dict[bool, dict[int, dict[str, Any]]]] = defaultdict(lambda: {False: {}, True: {}})
    for entry in ext_block.get("trajectories") or []:
        o = int(entry["origin"])
        for sc, arm_key in ((False, "false"), (True, "true")):
            tmap = entry.get(arm_key) or {}
            for tk, row in tmap.items():
                ext_trajectories[o][sc][int(tk)] = dict(row)
    for w in worlds_ext:
        o = int(w["origin"])
        sc = bool(w.get("self_connections", False))
        per_h = w.get("trajectory") or w.get("per_horizon") or []
        if type(per_h) is dict:
            for tk, row in per_h.items():
                ext_trajectories[o][sc][int(tk)] = dict(row)
        else:
            for row in per_h:
                tk = int(row.get("tick", row.get("horizon", 0)))
                ext_trajectories[o][sc][tk] = dict(row)
        final_t = int(w.get("horizon_ticks", w.get("physical_ticks", 0)))
        if final_t not in ext_trajectories[o][sc]:
            ext_trajectories[o][sc][final_t] = dict(w)

    for hkey, hval in ext_summaries.items():
        if not str(hkey).isdigit():
            continue
        tk = int(hkey)
        for row in (hval.get("worlds") if type(hval) is dict else None) or []:
            o = int(row["origin"])
            sc = bool(row.get("self_connections", False))
            ext_trajectories[o][sc].setdefault(tk, dict(row))

    # Lookup terminal world net energy for lineage audit when not stored on descendant rows.
    terminal_ne_by_origin_arm: dict[tuple[int, bool], float] = {}
    for o, arms in trajectories.items():
        for sc in (False, True):
            if arms[sc]:
                terminal_ne_by_origin_arm[(o, sc)] = _net_energy(arms[sc][max(arms[sc])])

    # Normalize flat agent records (supports nested {"agent": ...}, {"sixrow_weights": ...},
    # and flat eiel.sixrow_1024_handoff.v1 records with top-level strand_a/strand_b/diag/marks).
    norm_desc: list[dict[str, Any]] = []
    for entry in sampled_desc:
        if "agent" in entry and type(entry["agent"]) is dict:
            agent = entry["agent"]
            origin = int(entry.get("origin", agent.get("origin", 0)))
            tick = int(entry.get("tick", entry.get("sample_tick", agent.get("tick", 0))))
            use_self = bool(entry.get("self_connections", agent.get("sixrow_weights", {}).get("self_connections", False)))
            extinct = bool(entry.get("extinct", False))
            stratum = _map_stratum(entry.get("origin_stratum") or entry.get("stratum") or agent.get("sample_stratum"), extinct=extinct)
            sample_stratum = entry.get("sample_stratum") or agent.get("sample_stratum")
            protected = bool(entry.get("protected", False))
            world_ne = float(entry.get("world_net_energy", terminal_ne_by_origin_arm.get((origin, use_self), 0.0)))
            sw = agent.get("sixrow_weights")
            ancestry = dict(agent.get("ancestry") or {})
        else:
            agent = entry
            origin = int(agent.get("origin", 0))
            tick = int(agent.get("sample_tick", agent.get("tick", 0)))
            use_self = bool(agent.get("self_connections", (agent.get("sixrow_weights") or {}).get("self_connections", False)))
            extinct = bool(agent.get("extinct", False))
            stratum = _map_stratum(
                agent.get("origin_stratum") or agent.get("world_stratum") or agent.get("stratum") or agent.get("sample_stratum"),
                extinct=extinct,
            )
            sample_stratum = agent.get("sample_stratum")
            protected = bool(agent.get("protected", False))
            world_ne = float(agent.get("world_net_energy", terminal_ne_by_origin_arm.get((origin, use_self), 0.0)))
            sw = agent.get("sixrow_weights")
            if sw is None and "rows" in agent and ("strand_a" in agent or "summed_genes" in agent):
                sw = {
                    "rows": agent["rows"],
                    "max_rows": agent.get("max_rows", MAX_ROWS),
                    "strand_a": agent.get("strand_a"),
                    "strand_b": agent.get("strand_b"),
                    "strand_a_size": agent.get("strand_a_size", agent["rows"]),
                    "strand_b_size": agent.get("strand_b_size", agent["rows"]),
                    "summed_genes": agent.get("summed_genes"),
                    "diag": agent.get("diag"),
                    "marks_a": agent.get("marks_a"),
                    "marks_b": agent.get("marks_b"),
                    "self_connections": use_self,
                }
            ancestry = dict(agent.get("ancestry") or {})
        if sw is None:
            continue
        rows = int(sw["rows"])
        require(0 <= rows <= MAX_ROWS, f"descendant exceeded {MAX_ROWS} rows: {rows}")
        gen_depth = int(agent.get("generation_depth", ancestry.get("generation_depth", 0)))
        parent_a = int(agent.get("parent_a_uid", ancestry.get("parent_a_uid", 0)))
        parent_b = int(agent.get("parent_b_uid", ancestry.get("parent_b_uid", 0)))
        norm_desc.append({
            "origin": origin,
            "origin_cohort": agent.get("origin_cohort", entry.get("origin_cohort", "main")),
            "tick": tick,
            "self_connections": use_self,
            "extinct": extinct,
            "protected": protected,
            "world_net_energy": world_ne,
            "stratum_hint": stratum,
            "sample_stratum": sample_stratum,
            "uid": int(agent.get("uid", ancestry.get("uid", 0))),
            "generation_depth": gen_depth,
            "age": int(agent.get("age", 0)),
            "parent_a_uid": parent_a,
            "parent_b_uid": parent_b,
            "sixrow_weights": {**sw, "self_connections": use_self},
            "native_policy_weights": [int(v) for v in (agent.get("native_policy_weights") or [0] * 112)],
            "physiology": dict(agent.get("physiology") or {}),
            "exposure": dict(agent.get("exposure") or {}),
            "mutations": dict(agent.get("mutations") or {}),
        })

    # Normalize causal ablation per-origin rows
    ablation_origins: list[dict[str, Any]] = []
    raw_ab_list = (
        ablation_raw.get("per_origin_results")
        or ablation_raw.get("per_origin")
        or ablation_raw.get("origins")
        or ablation_raw.get("results")
        or (ablation_raw if type(ablation_raw) is list else [])
    )
    for row in raw_ab_list:
        ablation_origins.append(_extract_ablation_row(row))

    return {
        "init_rows": int(handoff.get("init_rows", 2)),
        "protected_origins": {int(o) for o in (handoff.get("protected_origins") or [])},
        "fork_tick": (ablation_raw.get("fork_horizon") or ablation_raw.get("fork_tick")) if type(ablation_raw) is dict else None,
        "post_fork_ticks": ablation_raw.get("post_fork_ticks") if type(ablation_raw) is dict else None,
        "worlds_main": worlds_main,
        "worlds_ext": worlds_ext,
        "trajectories": trajectories,
        "ext_trajectories": ext_trajectories,
        "horizon_summaries": horizon_summaries,
        "ext_summaries": ext_summaries,
        "ablation_origins": ablation_origins,
        "ablation_summary": ablation_raw if type(ablation_raw) is dict else {},
        "descendants": norm_desc,
    }


# ---------------------------------------------------------------------------
# Sub-analysis 1: First appearance & origin mechanism (silent copy vs mutation)
# ---------------------------------------------------------------------------

def analyze_first_appearance(norm: dict[str, Any]) -> dict[str, Any]:
    init_rows = norm["init_rows"]
    trajectories = norm["trajectories"]
    descendants = [d for d in norm["descendants"] if d["self_connections"]]

    first_diag_h: list[int] = []
    first_diag_pos_h: list[int] = []
    first_diag_neg_h: list[int] = []
    first_copy_h: list[int] = []
    first_lag7_hidden_h: list[int] = []
    first_lag7_action_h: list[int] = []
    t0_standing_origins = 0
    t0_total_origins = 0
    post_t0_new_origins = 0
    t0_pos_edges = 0
    t0_neg_edges = 0
    never_seen_origins = 0

    for origin in sorted(trajectories):
        tr = trajectories[origin][True]
        if not tr:
            continue
        ticks = sorted(tr)
        if 0 in tr:
            t0_total_origins += 1
            r0 = tr[0]
            has0 = int(r0.get("diag_nonzero_agents", 0)) > 0
            if has0:
                t0_standing_origins += 1
                t0_pos_edges += int(r0.get("diag_pos_edges", 0))
                t0_neg_edges += int(r0.get("diag_neg_edges", 0))
        fd = next((t for t in ticks if int(tr[t].get("diag_nonzero_agents", 0)) > 0), None)
        if fd is not None:
            first_diag_h.append(fd)
            if 0 in tr and int(tr[0].get("diag_nonzero_agents", 0)) == 0 and fd > 0:
                post_t0_new_origins += 1
        else:
            never_seen_origins += 1
        fp = next((t for t in ticks if int(tr[t].get("diag_pos_edges", 0)) > 0), None)
        fn = next((t for t in ticks if int(tr[t].get("diag_neg_edges", 0)) > 0), None)
        fc = next((t for t in ticks if int(tr[t].get("diag_copies", 0)) > 0), None)
        flh = next((t for t in ticks if int(tr[t].get("lag7_hidden_delta", 0)) > 0), None)
        fla = next((t for t in ticks if int(tr[t].get("lag7_action_delta", 0)) > 0), None)
        if fp is not None:
            first_diag_pos_h.append(fp)
        if fn is not None:
            first_diag_neg_h.append(fn)
        if fc is not None:
            first_copy_h.append(fc)
        if flh is not None:
            first_lag7_hidden_h.append(flh)
        if fla is not None:
            first_lag7_action_h.append(fla)

    # Sampled descendant-level provenance (especially rows >= init_rows via Strand marks!)
    prov_counts_all: Counter[str] = Counter()
    prov_counts_grown: Counter[str] = Counter()
    prov_by_sign: dict[str, Counter[str]] = {"+1": Counter(), "-1": Counter()}
    ages_pos: list[float] = []
    ages_neg: list[float] = []
    depths_pos: list[float] = []
    depths_neg: list[float] = []
    grown_row_diag_count = 0
    earliest_desc_diag_by_origin: dict[int, dict[str, Any]] = {}

    for d in sorted(descendants, key=lambda r: (r["origin"], r["tick"], r["generation_depth"], r["uid"])):
        c = express_sixrow_circuit(d["sixrow_weights"])
        if any(v != 0 for v in c["diag"]):
            earliest_desc_diag_by_origin.setdefault(
                d["origin"],
                {
                    "tick": d["tick"],
                    "age": d["age"],
                    "generation_depth": d["generation_depth"],
                    "diag": c["diag"],
                },
            )
            if any(v > 0 for v in c["diag"]):
                ages_pos.append(float(d["age"]))
                depths_pos.append(float(d["generation_depth"]))
            if any(v < 0 for v in c["diag"]):
                ages_neg.append(float(d["age"]))
                depths_neg.append(float(d["generation_depth"]))
        for dm in c["diag_marks"]:
            if dm["diag"] == 0:
                continue
            prov_counts_all[dm["provenance"]] += 1
            s_key = "+1" if dm["diag"] > 0 else "-1"
            prov_by_sign[s_key][dm["provenance"]] += 1
            if dm["row"] >= init_rows:
                grown_row_diag_count += 1
                prov_counts_grown[dm["provenance"]] += 1

    earliest_ticks = [v["tick"] for v in earliest_desc_diag_by_origin.values()]
    earliest_ages = [float(v["age"]) for v in earliest_desc_diag_by_origin.values()]
    earliest_depths = [float(v["generation_depth"]) for v in earliest_desc_diag_by_origin.values()]

    return {
        "init_rows": init_rows,
        "tick_0_standing_variation": {
            "origins_with_t0_snapshot": t0_total_origins,
            "origins_with_nonzero_diag_at_t0": t0_standing_origins,
            "origins_acquiring_diag_after_t0": post_t0_new_origins,
            "origins_never_observed_with_diag": never_seen_origins,
            "t0_diag_pos_edges": t0_pos_edges,
            "t0_diag_neg_edges": t0_neg_edges,
            "standing_variation_note": (
                "Founders initialize alleles uniformly in {-2,-1,0,+1,+2} across init_rows, "
                "so self_connections=True can express nonzero diag[i] at tick 0; "
                "rows >= init_rows distinguish post-birth silent_copy marks vs point mutations."
            ),
        },
        "first_horizon_distributions": {
            "diag_nonzero": dict(sorted(Counter(first_diag_h).items())),
            "diag_pos": dict(sorted(Counter(first_diag_pos_h).items())),
            "diag_neg": dict(sorted(Counter(first_diag_neg_h).items())),
            "diag_copy_event": dict(sorted(Counter(first_copy_h).items())),
            "lag7_hidden_delta": dict(sorted(Counter(first_lag7_hidden_h).items())),
            "lag7_action_delta": dict(sorted(Counter(first_lag7_action_h).items())),
        },
        "descendant_first_observed": {
            "origins_with_diag_descendant": len(earliest_desc_diag_by_origin),
            "tick_histogram": dict(sorted(Counter(earliest_ticks).items())),
            "age_stats": _median_iqr(earliest_ages),
            "generation_depth_stats": _median_iqr(earliest_depths),
            "pos_sign_age_stats": _median_iqr(ages_pos),
            "neg_sign_age_stats": _median_iqr(ages_neg),
            "pos_sign_depth_stats": _median_iqr(depths_pos),
            "neg_sign_depth_stats": _median_iqr(depths_neg),
        },
        "origin_mechanism_provenance": {
            "all_nonzero_diag_loci": dict(sorted(prov_counts_all.items())),
            "grown_rows_ge_init_rows": dict(sorted(prov_counts_grown.items())),
            "grown_row_diag_locus_count": grown_row_diag_count,
            "by_sign": {
                "+1": dict(sorted(prov_by_sign["+1"].items())),
                "-1": dict(sorted(prov_by_sign["-1"].items())),
            },
        },
    }


# ---------------------------------------------------------------------------
# Sub-analysis 2: Longitudinal benefit onset vs diagonal prevalence
# ---------------------------------------------------------------------------

def _align_horizons(
    trajectories: dict[int, dict[bool, dict[int, dict[str, Any]]]],
    label: str,
) -> dict[str, Any]:
    all_ticks = sorted({
        t
        for arms in trajectories.values()
        for tmap in arms.values()
        for t in tmap
    })
    rows: list[dict[str, Any]] = []
    for tick in all_ticks:
        surv_d: list[float] = []
        birth_d: list[float] = []
        energy_d: list[float] = []
        spoiled_d: list[float] = []
        alive_d: list[float] = []
        depth_d: list[float] = []
        true_surv = 0
        false_surv = 0
        n_pairs = 0
        carrier_worlds = 0
        true_alive_total = 0
        true_diag_agents_total = 0
        true_pos_edges = 0
        true_neg_edges = 0
        true_diag_copies = 0
        true_lag7_h = 0
        true_lag7_a = 0
        fixated_worlds = 0
        coexist_worlds = 0
        absent_living_worlds = 0
        extinct_true_worlds = 0
        prev_list: list[float] = []

        for origin in sorted(trajectories):
            tf = trajectories[origin][False].get(tick)
            tt = trajectories[origin][True].get(tick)
            if tf is None or tt is None:
                continue
            n_pairs += 1
            a_f = int(tf.get("alive", 0))
            a_t = int(tt.get("alive", 0))
            s_f = 0 if tf.get("extinct", a_f == 0) else 1
            s_t = 0 if tt.get("extinct", a_t == 0) else 1
            false_surv += s_f
            true_surv += s_t
            surv_d.append(float(s_t - s_f))
            birth_d.append(float(int(tt.get("births", 0)) - int(tf.get("births", 0))))
            energy_d.append(_net_energy(tt) - _net_energy(tf))
            spoiled_d.append(_spoiled_rate(tt) - _spoiled_rate(tf))
            alive_d.append(float(a_t - a_f))
            depth_d.append(float(int(tt.get("max_gen_depth", 0)) - int(tf.get("max_gen_depth", 0))))

            da = int(tt.get("diag_nonzero_agents", 0))
            true_alive_total += a_t
            true_diag_agents_total += da
            true_pos_edges += int(tt.get("diag_pos_edges", 0))
            true_neg_edges += int(tt.get("diag_neg_edges", 0))
            true_diag_copies += int(tt.get("diag_copies", 0))
            true_lag7_h += int(tt.get("lag7_hidden_delta", 0))
            true_lag7_a += int(tt.get("lag7_action_delta", 0))
            if da > 0:
                carrier_worlds += 1
            if a_t == 0:
                extinct_true_worlds += 1
            else:
                p = da / a_t
                prev_list.append(p)
                if p >= 0.99:
                    fixated_worlds += 1
                elif p > 0.0:
                    coexist_worlds += 1
                else:
                    absent_living_worlds += 1

        if n_pairs == 0:
            continue
        seed = 20261229 + tick
        rows.append({
            "tick": tick,
            "n_pairs": n_pairs,
            "true_survived": true_surv,
            "false_survived": false_surv,
            "true_survival_cp_bounds": yield_bounds.interval(true_surv, n_pairs),
            "false_survival_cp_bounds": yield_bounds.interval(false_surv, n_pairs),
            "deltas_true_minus_false": {
                "survival": paired_summary(surv_d, seed=seed + 1),
                "births": paired_summary(birth_d, seed=seed + 2),
                "net_energy": paired_summary(energy_d, seed=seed + 3),
                "spoiled_gather_rate": paired_summary(spoiled_d, seed=seed + 4),
                "alive": paired_summary(alive_d, seed=seed + 5),
                "max_gen_depth": paired_summary(depth_d, seed=seed + 6),
            },
            "prevalence_true_arm": {
                "carrier_world_count": carrier_worlds,
                "carrier_world_fraction": carrier_worlds / n_pairs,
                "pooled_agent_prevalence": (
                    (true_diag_agents_total / true_alive_total) if true_alive_total > 0 else 0.0
                ),
                "within_living_world_prevalence": _median_iqr(prev_list),
                "fixated_worlds": fixated_worlds,
                "coexistence_worlds": coexist_worlds,
                "absent_living_worlds": absent_living_worlds,
                "extinct_worlds": extinct_true_worlds,
                "diag_pos_edges": true_pos_edges,
                "diag_neg_edges": true_neg_edges,
                "pos_edge_fraction": (
                    true_pos_edges / (true_pos_edges + true_neg_edges)
                    if (true_pos_edges + true_neg_edges) > 0 else None
                ),
                "diag_copies_total": true_diag_copies,
                "lag7_hidden_delta_total": true_lag7_h,
                "lag7_action_delta_total": true_lag7_a,
            },
        })

    def _earliest(pred) -> int | None:
        return next((r["tick"] for r in rows if pred(r)), None)

    return {
        "panel": label,
        "horizons": rows,
        "onset_alignment": {
            "earliest_diag_present_tick": _earliest(lambda r: r["prevalence_true_arm"]["carrier_world_count"] > 0),
            "earliest_diag_copy_tick": _earliest(lambda r: r["prevalence_true_arm"]["diag_copies_total"] > 0),
            "earliest_lag7_action_delta_tick": _earliest(lambda r: r["prevalence_true_arm"]["lag7_action_delta_total"] > 0),
            "earliest_positive_survival_ci_tick": _earliest(
                lambda r: (r["deltas_true_minus_false"]["survival"]["ci95_low"] or 0.0) > 0.0
            ),
            "earliest_positive_births_ci_tick": _earliest(
                lambda r: (r["deltas_true_minus_false"]["births"]["ci95_low"] or 0.0) > 0.0
            ),
            "earliest_positive_net_energy_ci_tick": _earliest(
                lambda r: (r["deltas_true_minus_false"]["net_energy"]["ci95_low"] or 0.0) > 0.0
            ),
            "earliest_reduced_spoilage_ci_tick": _earliest(
                lambda r: (r["deltas_true_minus_false"]["spoiled_gather_rate"]["ci95_high"] or 0.0) < 0.0
            ),
        },
    }


def analyze_when_beneficial(norm: dict[str, Any]) -> dict[str, Any]:
    main_panel = _align_horizons(norm["trajectories"], "main_panel")
    ext_panel = _align_horizons(norm["ext_trajectories"], "extended_8192") if norm["ext_trajectories"] else None
    return {
        "main_panel": main_panel,
        "extended_panel": ext_panel,
    }


# ---------------------------------------------------------------------------
# Sub-analysis 3: Lineage spread, motifs, causal impact by motif, counterexamples
# ---------------------------------------------------------------------------

def compute_world_strata(norm: dict[str, Any]) -> dict[int, str]:
    final_true: dict[int, dict[str, Any]] = {}
    for o, arms in norm["trajectories"].items():
        if arms[True]:
            final_true[o] = arms[True][max(arms[True])]
    living_ne = sorted(_net_energy(w) for w in final_true.values() if not w.get("extinct", int(w.get("alive", 0)) == 0))
    if living_ne:
        q25 = living_ne[len(living_ne) // 4]
        q75 = living_ne[(3 * len(living_ne)) // 4]
    else:
        q25, q75 = 0.0, 0.0
    return {o: _assign_world_stratum(w, q25, q75) for o, w in final_true.items()}


def analyze_lineage_spread_and_motifs(norm: dict[str, Any]) -> dict[str, Any]:
    world_strata = compute_world_strata(norm)
    motif_counts_true: Counter[str] = Counter()
    motif_counts_false: Counter[str] = Counter()
    motif_by_stratum: dict[str, Counter[str]] = {s: Counter() for s in STRATA}
    sign_by_stratum: dict[str, Counter[str]] = {s: Counter() for s in STRATA}
    world_motifs: dict[int, Counter[str]] = defaultdict(Counter)
    world_signs: dict[int, Counter[str]] = defaultdict(Counter)
    classified_records: list[dict[str, Any]] = []
    motor_by_motif: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    # Build lineage records for archive_investigator.search_lineages
    lineage_entries: dict[int, dict[str, Any]] = {}

    for d in norm["descendants"]:
        circuit = express_sixrow_circuit(d["sixrow_weights"])
        m = classify_motif(circuit)
        o = d["origin"]
        stratum = (
            d["stratum_hint"] if d["stratum_hint"] in STRATA
            else world_strata.get(o, "extinct" if d["extinct"] else "ordinary")
        )
        if d["self_connections"]:
            motif_counts_true[m["motif"]] += 1
            motif_by_stratum[stratum][m["motif"]] += 1
            sign_by_stratum[stratum][m["sign_profile"]] += 1
            world_motifs[o][m["motif"]] += 1
            world_signs[o][m["sign_profile"]] += 1
            ms = m["motor_structure"]
            motor_by_motif[m["motif"]]["diag_gather_sum"].append(float(ms["diag_gather_sum"]))
            motor_by_motif[m["motif"]]["diag_rest_sum"].append(float(ms["diag_rest_sum"]))
            motor_by_motif[m["motif"]]["diag_gather_minus_rest"].append(float(ms["diag_gather_minus_rest"]))
            motor_by_motif[m["motif"]]["diag_gather_minus_move"].append(float(ms["diag_gather_minus_move"]))
        else:
            motif_counts_false[m["motif"]] += 1

        rec = {
            "origin": o,
            "uid": d["uid"],
            "tick": d["tick"],
            "self_connections": d["self_connections"],
            "stratum": stratum,
            "protected": d["protected"],
            "extinct": d["extinct"],
            "age": d["age"],
            "generation_depth": d["generation_depth"],
            "world_net_energy": d["world_net_energy"],
            "motif": m["motif"],
            "sign_profile": m["sign_profile"],
            "rows": m["rows"],
            "diag": circuit["diag"],
            "is_effective_selfloop": m["is_effective_selfloop"],
            "has_cascade_in": m["has_cascade_in"],
            "has_cascade_out": m["has_cascade_out"],
            "equation_summary": m["equation_summary"],
            "motor_structure": m["motor_structure"],
            "circuit": circuit,
        }
        classified_records.append(rec)

        if d["self_connections"]:
            le = lineage_entries.setdefault(o, {
                "lineage_id": f"origin:{o}",
                "stratum": "exceptional" if stratum == "surviving" else stratum,
                "terminal_score": d["world_net_energy"],
                "terminal_mutations": [],
                "ancestor_mutations": [],
                "_max_tick": -1,
            })
            mut_tag = f"{m['motif']}:{m['sign_profile']}"
            if d["tick"] > le["_max_tick"]:
                le["_max_tick"] = d["tick"]
                le["terminal_mutations"] = [mut_tag]
                le["terminal_score"] = d["world_net_energy"]
            le["ancestor_mutations"].append({
                "mutation_id": mut_tag,
                "tick": d["tick"],
                "effect_score": d["world_net_energy"],
                "loss_reason": "extinction" if d["extinct"] else "replaced_or_lost",
            })

    clean_lineages = []
    for le in lineage_entries.values():
        entry = {k: v for k, v in le.items() if k != "_max_tick"}
        clean_lineages.append(entry)
    lineage_audit = (
        ai.search_lineages(clean_lineages, protected_per_stratum=min(4, max(1, len(clean_lineages) // 4)), seed_tag="step2-selfloop-v1")
        if clean_lineages else {"counts": {}, "protected_reference": [], "protected_sha256": None, "lost_useful_mutations": []}
    )

    # Compare causal ablation impact (intact - diag_ablated & intact - diag_flipped) across dominant motif & sign!
    ablation_by_motif: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    ablation_by_sign: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    ablation_counterexamples: list[dict[str, Any]] = []
    for row in norm["ablation_origins"]:
        o = int(row["origin"])
        dom_motif = world_motifs[o].most_common(1)[0][0] if world_motifs[o] else "unsampled"
        dom_sign = world_signs[o].most_common(1)[0][0] if world_signs[o] else "unsampled"
        for key in ("survival", "post_fork_ticks", "births", "net_energy", "spoiled_gather_rate"):
            d_ab = row.get(f"intact_minus_ablated_{key}")
            d_fl = row.get(f"intact_minus_flipped_{key}")
            if d_ab is not None:
                ablation_by_motif[dom_motif][f"ablated_{key}"].append(float(d_ab))
                ablation_by_sign[dom_sign][f"ablated_{key}"].append(float(d_ab))
            if d_fl is not None:
                ablation_by_motif[dom_motif][f"flipped_{key}"].append(float(d_fl))
                ablation_by_sign[dom_sign][f"flipped_{key}"].append(float(d_fl))
        ne_delta = row.get("intact_minus_ablated_net_energy")
        sv_delta = row.get("intact_minus_ablated_survival")
        if (ne_delta is not None and float(ne_delta) <= 0.0) or (sv_delta is not None and float(sv_delta) < 0.0):
            ablation_counterexamples.append({
                "origin": o,
                "dominant_motif": dom_motif,
                "dominant_sign": dom_sign,
                "intact_minus_ablated_net_energy": ne_delta,
                "intact_minus_ablated_survival": sv_delta,
                "intact_minus_flipped_net_energy": row.get("intact_minus_flipped_net_energy"),
            })

    def _pack_ab_table(bucket: dict[str, dict[str, list[float]]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, metrics in sorted(bucket.items()):
            out[k] = {
                "n_origins": max((len(v) for v in metrics.values()), default=0),
                "metrics": {m_name: paired_summary(vals, seed=901 + len(m_name)) for m_name, vals in sorted(metrics.items())},
            }
        return out

    motor_summary = {
        m_name: {metric: _median_iqr(vals) for metric, vals in sorted(md.items())}
        for m_name, md in sorted(motor_by_motif.items())
    }

    return {
        "total_sampled_descendants": len(classified_records),
        "true_arm_motif_counts": dict(sorted(motif_counts_true.items())),
        "false_arm_motif_counts": dict(sorted(motif_counts_false.items())),
        "motif_by_stratum": {s: dict(sorted(c.items())) for s, c in motif_by_stratum.items()},
        "sign_by_stratum": {s: dict(sorted(c.items())) for s, c in sign_by_stratum.items()},
        "motor_structure_by_motif": motor_summary,
        "ablation_impact_by_motif": _pack_ab_table(ablation_by_motif),
        "ablation_impact_by_sign": _pack_ab_table(ablation_by_sign),
        "ablation_counterexamples": ablation_counterexamples[:64],
        "ablation_counterexample_count": len(ablation_counterexamples),
        "lineage_audit": lineage_audit,
        "_classified_records": classified_records,
    }


# ---------------------------------------------------------------------------
# Sub-analysis 4: Deterministic symbolic/recurrence extraction via archive_investigator
# ---------------------------------------------------------------------------

def _simulate_native_energy_case(
    circuit: dict[str, Any],
    row_idx: int,
    order: str,
    side: str,
    *,
    h0: int = 0,
    start_energy: int = 24,
    delta_good: int = 7,
    delta_bad: int = -9,
) -> dict[str, Any]:
    h = [0] * circuit["rows"]
    h[row_idx] = h0
    energy = start_energy
    balances: list[int] = []
    hidden_trace: list[int] = []
    transitions: list[dict[str, Any]] = []
    g_even = 0
    for step_idx, ch in enumerate(order, 1):
        good = int(ch)
        prev_h = h[row_idx]
        energy += delta_good if good else delta_bad
        if step_idx % 2 == 0:
            g_even += good
        h = apply_sixrow_net(circuit, h, energy)
        next_h = h[row_idx]
        transitions.append({
            "step": step_idx,
            "energy": energy,
            "prev_h": prev_h,
            "next_h": next_h,
            "good": good,
        })
        balances.append(energy)
        hidden_trace.append(next_h)
    return {
        "id": f"{order}:{side}",
        "order": order,
        "side": side,
        "length": len(order),
        "k": len(order) // 2 if len(order) % 2 == 0 else None,
        "g_even": g_even,
        "good_total": sum(int(c) for c in order),
        "last_1": order[-1],
        "last_2": order[-2:] if len(order) >= 2 else order,
        "last_3_balances": tuple(balances[-3:]),
        "balances": balances,
        "hidden_trace": hidden_trace,
        "final_h": h[row_idx],
        "final_energy": energy,
        "transitions": transitions,
    }


def extract_symbolic_for_record(rec: dict[str, Any]) -> dict[str, Any]:
    """Run ``archive_investigator`` symbolic/recurrence extraction on one circuit."""
    circuit = rec["circuit"]
    diag_rows = [i for i in range(circuit["rows"]) if circuit["diag"][i] != 0]
    row_idx = diag_rows[0] if diag_rows else 0
    base = {
        "origin": rec["origin"],
        "uid": rec["uid"],
        "tick": rec["tick"],
        "stratum": rec["stratum"],
        "motif": rec["motif"],
        "sign_profile": rec["sign_profile"],
        "rows": rec["rows"],
        "target_row": row_idx,
        "diag": circuit["diag"],
        "equation_summary": rec["equation_summary"],
    }
    if circuit["rows"] == 0:
        return {**base, "classification": "no_rows", "step_fit": None, "closed_form": None, "rival_winner": None}

    train_orders = (
        "10", "01", "11", "00",
        "1010", "0110", "0101", "1100", "1110", "0001",
        "101010", "010101", "011010", "100101", "111100", "000011",
    )
    unseen_orders = ("01101010", "01010110", "1010101010", "0101010101", "001100110011", "110011001100")
    train_cases = [_simulate_native_energy_case(circuit, row_idx, o, "A") for o in train_orders]
    unseen_cases = [_simulate_native_energy_case(circuit, row_idx, o, "A") for o in unseen_orders]
    train_transitions = [t for c in train_cases for t in c["transitions"]]

    try:
        step_fit = ai.fit_linear_step_recurrence(train_transitions, clip_bound=STATE_CLIP)
    except ValueError as exc:
        return {
            **base,
            "classification": "non_identifiable_1row",
            "fit_error": str(exc),
            "step_fit": None,
            "closed_form": None,
            "rival_winner": None,
            "interventions": None,
        }

    closed_form = None
    rival_summary = None
    exact_unseen = False
    unseen_counterexamples: list[dict[str, Any]] = []
    if step_fit["exact_clipped"] and Fraction(step_fit["b"]) == -1 and Fraction(step_fit["c"]) == 0:
        closed_form = ai.derive_alternating_closed_form(step_fit, h0=0, delta_good=7, delta_bad=-9)
        rivals = ai.compare_rival_models(train_cases, unseen_cases, closed_form)
        parity = next(m for m in rivals["models"] if m["name"] == "alternating_parity")
        exact_unseen = bool(parity["unseen"]["exact"])
        unseen_counterexamples = parity["unseen"]["counterexamples"]
        rival_summary = {
            "winner": rivals["winner"],
            "alternating_unseen_exact": exact_unseen,
            "alternating_unseen_evaluated": parity["unseen"]["evaluated"],
            "counterexample_count": len(unseen_counterexamples),
        }
    else:
        a = Fraction(step_fit["a"])
        b = Fraction(step_fit["b"])
        c = Fraction(step_fit["c"])
        unseen_ok = True
        for uc in unseen_cases:
            for tr in uc["transitions"]:
                raw = a * tr["energy"] + b * tr["prev_h"] + c
                pred = _clip(int(raw), STATE_CLIP) if raw.denominator == 1 else max(-STATE_CLIP, min(STATE_CLIP, float(raw)))
                if pred != tr["next_h"]:
                    unseen_ok = False
                    unseen_counterexamples.append({
                        "order": uc["order"],
                        "step": tr["step"],
                        "observed": tr["next_h"],
                        "predicted": pred,
                    })
                    if len(unseen_counterexamples) >= 8:
                        break
            if len(unseen_counterexamples) >= 8:
                break
        exact_unseen = unseen_ok

    # Copy-only readout intervention on target row motor vector.
    motor_vec = tuple(int(v) for v in circuit["out"][row_idx])
    h_a = unseen_cases[0]["final_h"]
    h_b = unseen_cases[1]["final_h"]
    inter = ai.run_interventions([0] * ACTIONS, h_a, h_b, gain=GAIN, motor=motor_vec)
    epistemic = ai.classify_finding(
        train_exact=bool(step_fit["exact_clipped"]),
        unseen_exact=exact_unseen,
        symbolic_verified=bool(step_fit["exact_clipped"] and exact_unseen),
        interventions_causal=all(
            inter["checks"][k]
            for k in (
                "reset_eliminates_difference",
                "ablation_eliminates_difference",
                "exchange_transfers_winners",
                "restoration_exact",
            )
        ),
        bounded_approximation=False,
        counterexample_count=len(unseen_counterexamples),
    )

    # Retain clipping-boundary stress counterexample on constant +energy run.
    clip_case = _simulate_native_energy_case(circuit, row_idx, "1" * 200, "clip", start_energy=24)
    was_clipped = any(abs(v) >= STATE_CLIP for v in clip_case["hidden_trace"])
    return {
        **base,
        "classification": epistemic,
        "step_fit": {
            "a": step_fit["a"],
            "b": step_fit["b"],
            "c": step_fit["c"],
            "expression": step_fit["expression"],
            "exact_clipped": step_fit["exact_clipped"],
            "is_alternating": step_fit["is_alternating"],
            "counterexample_count": len(step_fit["counterexamples"]),
        },
        "closed_form": closed_form,
        "rival_summary": rival_summary,
        "unseen_exact": exact_unseen,
        "unseen_counterexamples": unseen_counterexamples[:8],
        "intervention_checks": inter["checks"],
        "clipping_stress_hit_bound": was_clipped,
    }


def extract_representative_symbolics(
    classified_records: list[dict[str, Any]],
    *,
    max_per_stratum: int = 2,
) -> dict[str, Any]:
    true_recs = [r for r in classified_records if r["self_connections"]]
    chosen: list[dict[str, Any]] = []
    seen: set[tuple[int, int, int]] = set()
    # Select representative diagonal-carrying circuits across all 4 strata
    for stratum in STRATA:
        pool = [r for r in true_recs if r["stratum"] == stratum and any(v != 0 for v in r["diag"])]
        pool.sort(key=lambda r: (
            -int(r["is_effective_selfloop"]),
            digest(["sym-rep", stratum, r["origin"], r["uid"], r["tick"]]),
        ))
        for rec in pool[:max_per_stratum]:
            key = (rec["origin"], rec["uid"], rec["tick"])
            if key not in seen:
                seen.add(key)
                chosen.append(rec)
    # Also ensure at least one representative per observed motif family (up to 6 extras)
    for motif in MOTIF_FAMILIES:
        if any(r["motif"] == motif for r in chosen):
            continue
        match = sorted(
            (r for r in true_recs if r["motif"] == motif),
            key=lambda r: digest(["sym-motif", motif, r["origin"], r["uid"], r["tick"]]),
        )
        if match:
            rec = match[0]
            key = (rec["origin"], rec["uid"], rec["tick"])
            if key not in seen:
                seen.add(key)
                chosen.append(rec)

    extractions = [extract_symbolic_for_record(rec) for rec in chosen]
    # Anomaly scan across sampled records on active diagonal count.
    anom_rows = [
        {
            "id": f"o{r['origin']}_u{r['uid']}_t{r['tick']}",
            "stratum": r["stratum"],
            "n_diag": sum(1 for v in r["diag"] if v != 0),
        }
        for r in true_recs
    ]
    anomalies = ai.detect_anomalies(anom_rows, "n_diag", group_keys=("stratum",)) if anom_rows else None
    return {
        "extracted_count": len(extractions),
        "extractions": extractions,
        "diag_count_anomalies": {
            "flagged_count": anomalies["flagged_count"] if anomalies else 0,
            "median": anomalies["median"] if anomalies else None,
            "mad": anomalies["mad"] if anomalies else None,
            "iqr": anomalies["iqr"] if anomalies else None,
        },
    }


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def analyze_handoff(
    handoff: dict[str, Any],
    *,
    max_symbolic_per_stratum: int = 2,
) -> dict[str, Any]:
    """Run complete Step 2 evolutionary history & motif analysis."""
    t0 = time.perf_counter()
    norm = normalize_handoff(handoff)
    first_app = analyze_first_appearance(norm)
    beneficial = analyze_when_beneficial(norm)
    spread = analyze_lineage_spread_and_motifs(norm)
    classified = spread.pop("_classified_records")
    symbolics = extract_representative_symbolics(
        classified,
        max_per_stratum=max_symbolic_per_stratum,
    )

    # Compact per-motif/sign summary without raw large circuit dumps.
    source_sha = digest(handoff)
    scientific_payload = {
        "schema": SCHEMA,
        "experimental_status": "unqualified",
        "erg_commissioned": False,
        "execution_authority": False,
        "max_rows": MAX_ROWS,
        "input_mode": "native_energy",
        "externally_supplied_computation": False,
        "native_sensors_unchanged": True,
        "source_handoff_sha256": source_sha,
        "counts": {
            "main_worlds": len(norm["worlds_main"]),
            "extended_worlds": len(norm["worlds_ext"]),
            "paired_origins_main": len(norm["trajectories"]),
            "paired_origins_extended": len(norm["ext_trajectories"]),
            "ablation_origins": len(norm["ablation_origins"]),
            "sampled_descendants": len(norm["descendants"]),
            "protected_origins": len(norm["protected_origins"]),
        },
        "first_appearance": first_app,
        "when_beneficial": beneficial,
        "lineage_spread_and_motifs": spread,
        "symbolic_extractions": symbolics,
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
        "envelope": seal("selfloop-history", {"scientific_sha256": sci_sha}),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="EIMF Step 2 self-connection evolutionary history analysis")
    parser.add_argument("--handoff", required=True, help="Path to 1,024-origin handoff JSON")
    parser.add_argument("--out", required=True, help="Path to write sealed JSON report")
    parser.add_argument("--max-symbolic-per-stratum", type=int, default=2)
    args = parser.parse_args(argv)
    data = load(args.handoff)
    result = analyze_handoff(data, max_symbolic_per_stratum=args.max_symbolic_per_stratum)
    Path(args.out).write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {args.out} scientific_sha256={result['scientific_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
