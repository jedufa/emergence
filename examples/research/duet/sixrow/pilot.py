"""P2 flagship <=6-row evolutionary pilot with 10-stage funnel and Item 2/3/4/5/8 corrections.

Runs fresh independent origins across the four evolving arms (``active``,
``masked``, ``uninformative``, ``baseline``) strictly within ``<= 6``
computational rows, plus isolated diagnostic references (``inactive``,
``adaptive``) strictly outside evolving reference populations.

Key guarantees:
- Reuses ``examples.research.duet.sixrow`` durable CUDA/CPU execution.
- Item 2 (corrected interpretation): Wave 2's 256-origin pilot evolved on a
  strictly lower-triangular topology lacking self-connections (``j < i``,
  ``self_connections=False``) using externally supplied ``x = 127 * cue * obs_fb``,
  whereas the diagnostic references (``ref_sixrow_selfloop_positive_1row`` with
  ``j <= i`` and ``adaptive`` with ``ref_pol``) could use self-connections /
  persistent state. Therefore that pilot did NOT test evolvable self-connections
  within 6 rows and MUST NOT be interpreted as showing 6-row evolution fails
  when self-connections are evolvable.
- Item 3 (representability enforcement): Every positive control paired with
  an evolutionary experiment is verified representable by that arm's actual
  inherited architecture (``j < i`` vs ``j <= i``), input mode
  (``native_energy`` vs ``external_signed_evidence``), and native 7-action
  decision rule via ``contract.validate_positive_control``. Any reference using
  outside capabilities is segregated under ``external_diagnostic_references``
  (``representable_by_evolving_arm=False``).
- Item 4 (opt-in self-connection comparison): ``run_self_connection_comparison``
  compares ``self_connections=False`` vs ``self_connections=True`` on matched
  origins under ``input_mode="native_energy"`` (isolated from sensor/motor
  changes), verifying CPU/CUDA parity, diagonal-loop presence, and lag-7
  counterfactual sensitivity.
- Item 5 (input separation): Explicitly distinguishes ``native_energy``
  (end-of-tick energy, unchanged native ``features[8]`` scent) from legacy
  ``external_signed_evidence`` (``x = 127 * cue * obs_fb``,
  ``features[8] = 16 * cue``, ``externally_supplied_computation=True``).
- Item 8 (hash separation): ``scientific_sha256`` hashes ONLY deterministic
  scientific content (excluding timings, timestamps, and temp ``build_sha256``),
  separate from ``execution_metadata`` and ``execution_metadata_sha256``.
"""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import time
from typing import Any

from examples.research.duet.eimf import ecology_calibration as eco_cal
from examples.research.duet.eimf import rev02
from examples.research.duet.eimf import signed_schedule as sched
from examples.research.duet.eimf import sixrow_accessibility as sa
from examples.research.duet.eimf import yield_bounds
from examples.research.duet.eimf.records import digest, require

from . import (
    ALL_ARMS,
    DIAGNOSTIC_ARMS,
    EVOLVING_ARMS,
    MAX_ROWS,
    arm_metadata,
    contract as cp,
    make_request,
    preview_schedule,
    run_sixrow_campaign,
    runner as sr,
)

SCHEMA = "eiel.sixrow_pilot.v1"
FUNNEL_STAGES = (
    "assignment",
    "establishment",
    "reproduction",
    "mutation_opportunity",
    "discovery",
    "expression",
    "benefit",
    "transmission",
    "retention",
    "generalization",
)
STATE_CLIP = 1023
GAIN = 96
EVIDENCE_SCALE = 127
REST = 0
GATHER = 5

# Fresh origins/seeds strictly disjoint from Wave 1 and durable test suites.
DEFAULT_N_ORIGINS = 256
DEFAULT_ORIGIN_BASE = 1_300_000_003
DEFAULT_ORIGIN_STRIDE = 1009
DEFAULT_FIELD_SEED = 401_009
DEFAULT_SCHEDULE_SEED = 502_027
DEFAULT_PREREG_SEED = 2026122902
DEFAULT_HORIZON = 4096
DEFAULT_SAMPLE_HORIZONS = (0, 256, 512, 1024, 2048, 4096)
DEFAULT_SAMPLE_SIZE = 6
DEFAULT_PROTECTED_FRACTION = 0.25
MIN_PROTECTED_FRACTION = 0.20

DEFAULT_ECOLOGY: dict[str, Any] = {
    "p_bad": 0.55,
    "good_marker_p_bad": 0.0,
    "cue_reliability": 1.0,
    "uncertainty_mode": "spatial",
    "block_ticks": 8,
    "uptake_base": 8,
    "movement_cost": 1,
    "carrying_base": 80,
    "carrying_variation": 15,
    "growth_base": 4,
    "growth_variation": 2,
    "wdl_damage": 0,
    "jungle_damage_threshold": 64,
    "eed_loss_shift": 5,
    "controller_cost": 1,
    "mutation_prob_per_1024": 8,
    "resize_prob_per_1024": 24,
    "uninformative_mode": "unrelated",
}
DEFAULT_SCHEDULE: dict[str, Any] = {
    "mode": "unseen_irregular",
    "switch_prob": 0.04,
    "blank_prob": 0.08,
    "dwell_range": [16, 32],
    "initial_polarity": None,
}

# Precomputed cue-relabeled/parity constants matching rev02.py.
_PARITY_GAPS = rev02.PARITY_GAP_PAIRS
_MIN_POST_SWITCH = rev02.MIN_INFORMATIVE_POST_SWITCH
_REV02_FAMILIES = (
    "unseen_irregular",
    "steady_and_blanks",
    "mixed_parity_gaps",
    "cue_relabeling",
    "matched_recent_history",
    "interventions",
)


# ---------------------------------------------------------------------------
# Exact strictly lower-triangular W32 mem::Net semantics (genes.hpp)
# ---------------------------------------------------------------------------

def _sign(value: int) -> int:
    return int(value > 0) - int(value < 0)


def _clip_state(value: int) -> int:
    return max(-STATE_CLIP, min(STATE_CLIP, value))


def _offset_length(rows: int) -> int:
    return rows * (rows + 9)


def express_dag_net(summed_genes: list[int], rows: int) -> dict[str, Any]:
    """Express summed diploid alleles matching ``experience/cuda/genes.hpp``.

    CRITICAL: ``mem::Net`` is strictly lower-triangular (``j < i``), with NO
    diagonal self-loops. Its maximum finite impulse memory is ``rows - 1``
    ticks (at most 5 ticks for ``rows <= 6``).
    """
    require(0 <= rows <= MAX_ROWS, f"rows must be in [0, {MAX_ROWS}], got {rows}")
    expected_len = _offset_length(rows)
    require(len(summed_genes) >= expected_len, "summed_genes shorter than OFFSETS[rows]")
    sense: list[int] = []
    edges: list[list[int]] = []
    out: list[list[int]] = []
    for i in range(rows):
        base = _offset_length(i)
        sense.append(_sign(int(summed_genes[base])))
        row_edges = [_sign(int(summed_genes[base + 9 + 2 * j])) for j in range(i)]
        edges.append(row_edges)
        out.append([int(summed_genes[base + 2 + a]) for a in range(7)])
    has_sensory = any(s != 0 for s in sense)
    has_edge = any(e != 0 for row_e in edges for e in row_e)
    has_motor_contrast = any(len(set(row_o)) > 1 for row_o in out)
    # Structural path depth from any sensory input to any motor-contrast row.
    longest = [0] * rows
    deepest = 0
    for i in range(rows):
        d = 1 if sense[i] != 0 else 0
        for j in range(i):
            if edges[i][j] != 0 and longest[j] > 0 and longest[j] >= d:
                d = longest[j] + 1
        longest[i] = d
        if d > deepest and len(set(out[i])) > 1:
            deepest = d
    return {
        "rows": rows,
        "sense": sense,
        "edges": edges,
        "out": out,
        "strictly_lower_triangular": True,
        "max_blank_retention_ticks": max(0, deepest - 1),
        "has_sensory": has_sensory,
        "has_edge": has_edge,
        "has_motor_contrast": has_motor_contrast,
        "circuit_depth": deepest,
        "candidate_topology": bool(rows >= 1 and has_sensory and has_motor_contrast and deepest >= 1),
    }


def step_dag_net(net: dict[str, Any], h: list[int], x: int) -> list[int]:
    """Exact replica of ``mem::Net::apply`` (descending order, ``j < i``)."""
    rows = net["rows"]
    sense = net["sense"]
    edges = net["edges"]
    after = [0] * rows
    for i in range(rows - 1, -1, -1):
        v = sense[i] * x
        row_e = edges[i]
        for j in range(i):
            v += h[j] * row_e[j]
        after[i] = _clip_state(v)
    return after


def dag_motor_offsets(net: dict[str, Any], h: list[int], gain: int = GAIN) -> list[int]:
    """Exact replica of ``mem::Net::scores`` (``gain=96``)."""
    rows = net["rows"]
    out = net["out"]
    offsets = [0] * 7
    for i in range(rows):
        v = _sign(h[i]) * gain
        if v == 0:
            continue
        row_o = out[i]
        for a in range(7):
            offsets[a] += v * row_o[a]
    return offsets


def native_logits_from_features(
    policy_weights: list[int],
    features: list[int],
    offsets: list[int],
) -> tuple[list[int], int]:
    """Compute exact W32 7-action logits and lowest-index winning action."""
    require(len(policy_weights) == 112, "native_policy_weights must have length 112")
    require(len(features) == 16, "features must have length 16")
    require(len(offsets) == 7, "offsets must have length 7")
    logits = [
        sum(features[f] * policy_weights[16 * a + f] for f in range(16)) + offsets[a]
        for a in range(7)
    ]
    return logits, logits.index(max(logits))


def native_action_for_cue(
    net: dict[str, Any],
    h: list[int],
    policy_weights: list[int],
    cue: int,
    *,
    base_features: list[int] | None = None,
    gain: int = GAIN,
) -> dict[str, Any]:
    """Evaluate exact W32 native 7-action decision for ``cue in {-1, 0, +1}``."""
    feats = list(rev02.native_features(cue) if base_features is None else base_features)
    feats[8] = max(-127, min(127, 16 * cue))
    offsets = dag_motor_offsets(net, h, gain=gain)
    logits, action = native_logits_from_features(policy_weights, feats, offsets)
    other_best = max(logits[a] for a in range(7) if a != GATHER)
    return {
        "cue": cue,
        "features": feats,
        "offsets": offsets,
        "logits": logits,
        "action": action,
        "gather_margin": logits[GATHER] - other_best,
    }


def _agent_base_features(agent: dict[str, Any]) -> list[int]:
    fl = agent.get("features_and_logits")
    if fl is not None and len(fl.get("features", ())) == 16:
        return [int(v) for v in fl["features"]]
    phys = agent.get("physiology", {})
    return rev02.native_features(
        0,
        energy=int(phys.get("energy", 64)),
        health=int(phys.get("health", 64)),
        age=int(agent.get("age", 16)),
        uid=int(agent.get("uid", 1)),
    )


def _agent_dag_net(agent: dict[str, Any]) -> dict[str, Any]:
    sw = agent["sixrow_weights"]
    rows = int(sw["rows"])
    require(0 <= rows <= MAX_ROWS, f"controller rows exceeded limit: {rows}")
    return express_dag_net([int(v) for v in sw["summed_genes"]], rows)


# ---------------------------------------------------------------------------
# Preregistration & origin generation
# ---------------------------------------------------------------------------

def build_origin_ids(
    n_origins: int = DEFAULT_N_ORIGINS,
    base_origin: int = DEFAULT_ORIGIN_BASE,
    stride: int = DEFAULT_ORIGIN_STRIDE,
) -> list[int]:
    require(1 <= n_origins <= 1024, "n_origins must be in [1, 1024]")
    require(base_origin >= 1 and stride >= 1, "base_origin and stride must be >= 1")
    origins = [base_origin + stride * i for i in range(n_origins)]
    require(origins[-1] <= 2**31 - 1, "origin id exceeds signed 32-bit bound")
    return origins


def select_protected_origins(
    origins: list[int],
    *,
    prereg_seed: int = DEFAULT_PREREG_SEED,
    min_fraction: float = MIN_PROTECTED_FRACTION,
    target_fraction: float = DEFAULT_PROTECTED_FRACTION,
) -> list[int]:
    """Deterministically preregister >= min_fraction random protected origins."""
    require(len(origins) >= 1, "origins must be non-empty")
    require(0.0 < min_fraction <= target_fraction <= 1.0, "invalid protection fractions")
    n_min = math.ceil(min_fraction * len(origins))
    n_target = max(n_min, math.ceil(target_fraction * len(origins)))
    ranked = sorted(
        origins,
        key=lambda o: sha256(f"protect:{prereg_seed}:{o}".encode("ascii")).digest(),
    )
    return sorted(ranked[:n_target])


# ---------------------------------------------------------------------------
# Offline REV-02 genome scoring (strictly reusing Wave 1 schedules & controls)
# ---------------------------------------------------------------------------

def _build_rev02_panel_pool(panel_seed: int) -> dict[str, Any]:
    unseen = sched.v2_schedule(panel_seed, 128, mode="unseen_irregular", dwell_range=(16, 32), blank_prob=0.08)
    steady = sched.v2_schedule(panel_seed + 1_000_000, 80, mode="steady")
    blanks = sched.v2_schedule(panel_seed + 2_000_000, 96, mode="blanks_no_reversal", blank_prob=0.12)
    parity = {
        f"gap_{ga}_{gb}_pol_{ip}": rev02._deterministic_gap_steps(ga, gb, ip, dwell=16)
        for ga, gb in _PARITY_GAPS
        for ip in (1, -1)
    }
    unr_fb = [
        (1 if (sha256(f"unr:{panel_seed}:{int(s['tick'])}".encode("ascii")).digest()[0] & 1) else -1)
        for s in unseen["steps"]
    ]
    return {
        "panel_seed": panel_seed,
        "unseen": unseen,
        "unseen_unrelated_fb": unr_fb,
        "steady": steady,
        "blanks": blanks,
        "parity": parity,
    }


def _make_action_cache(
    net: dict[str, Any],
    policy: list[int],
    base_feats: list[int],
) -> tuple[dict[tuple[int, int, int], int], list[tuple[int, int, int]], tuple[int, ...]]:
    """Precompute base logits for cues (-1, 0, +1) and fast action lookup."""
    base_logits: dict[int, list[int]] = {}
    for cue in (-1, 0, 1):
        feats = list(base_feats)
        feats[8] = max(-127, min(127, 16 * cue))
        base_logits[cue] = [
            sum(feats[f] * policy[16 * a + f] for f in range(16))
            for a in range(7)
        ]
    # Also return compact cache keyed by (cue, tuple(sign(h))) -> action (fast exact memo).
    rows = net["rows"]
    out = net["out"]
    memo: dict[tuple[tuple[int, ...], int], int] = {}

    def _act(h: list[int], cue: int) -> int:
        hs = tuple(1 if v > 0 else (-1 if v < 0 else 0) for v in h)
        key = (hs, cue)
        cached = memo.get(key)
        if cached is not None:
            return cached
        bl = base_logits[cue]
        best_a = 0
        best_v = bl[0] + sum(hs[i] * GAIN * out[i][0] for i in range(rows))
        for a in range(1, 7):
            v = bl[a] + sum(hs[i] * GAIN * out[i][a] for i in range(rows))
            if v > best_v:
                best_v = v
                best_a = a
        memo[key] = best_a
        return best_a

    return _act  # type: ignore[return-value]


def _eval_dag_trace(
    net: dict[str, Any],
    policy: list[int],
    base_feats: list[int],
    steps: list[dict[str, Any]],
    *,
    feedback_arm: str = "informative",
    cue_relabel: bool = False,
    intervention: str | None = None,
    seed: int = 0,
    unr_fb: list[int] | None = None,
    act_fn: Any = None,
) -> dict[str, Any]:
    rows = net["rows"]
    if act_fn is None:
        act_fn = _make_action_cache(net, policy, base_feats)
    h = [0] * rows
    h_zero = [0] * rows
    sense = net["sense"]
    edges = net["edges"]
    opp_since_switch = 0
    n_eval = 0
    n_both_signed = 0
    n_all_three = 0
    n_mid_shift = 0
    n_action_diff_vs_zero = 0

    for idx, step in enumerate(steps):
        tick = int(step["tick"])
        base_cue = int(step["cue_sign"])
        cue = -base_cue if cue_relabel else base_cue
        true_pol = int(step["polarity"])
        phys_fb = (1 if (base_cue * true_pol > 0) else -1) if base_cue != 0 else 0
        if feedback_arm == "informative":
            obs_fb = phys_fb
        elif feedback_arm == "omitted":
            obs_fb = 0
        elif feedback_arm == "scrambled":
            obs_fb = -phys_fb if (tick % 2 == 1) else phys_fb
        elif feedback_arm == "unrelated":
            if unr_fb is not None:
                obs_fb = unr_fb[idx] if cue != 0 else 0
            else:
                h_bit = sha256(f"unr:{seed}:{tick}".encode("ascii")).digest()[0] & 1
                obs_fb = (1 if h_bit else -1) if cue != 0 else 0
        else:
            raise ValueError(f"unsupported feedback_arm {feedback_arm!r}")

        if step.get("switched"):
            opp_since_switch = 0
        if opp_since_switch >= _MIN_POST_SWITCH:
            h_probe = h_zero if intervention == "reset" else h
            eff_pol = -true_pol if cue_relabel else true_pol
            a_pos = act_fn(h_probe, 1)
            a_neg = act_fn(h_probe, -1)
            a_mid = act_fn(h_probe, 0)
            a_zero_mid = act_fn(h_zero, 0)
            if a_mid != a_zero_mid:
                n_action_diff_vs_zero += 1
            ok_pos = (a_pos == GATHER) if eff_pol > 0 else (a_pos != GATHER)
            ok_neg = (a_neg == GATHER) if eff_pol < 0 else (a_neg != GATHER)
            ok_mid = (a_mid == GATHER) if eff_pol > 0 else (a_mid != GATHER)
            n_eval += 1
            if ok_pos and ok_neg:
                n_both_signed += 1
            if ok_pos and ok_neg and ok_mid:
                n_all_three += 1
            if ok_mid:
                n_mid_shift += 1

        x = EVIDENCE_SCALE * cue * obs_fb
        if rows:
            # Inlined exact mem::Net::apply (descending order, j < i).
            nxt = [0] * rows
            for i in range(rows - 1, -1, -1):
                v = sense[i] * x
                row_e = edges[i]
                for j in range(i):
                    v += h[j] * row_e[j]
                nxt[i] = STATE_CLIP if v > STATE_CLIP else (-STATE_CLIP if v < -STATE_CLIP else v)
            h = nxt
        if base_cue != 0:
            opp_since_switch += 1

    return {
        "evaluated_probes": n_eval,
        "abstained": (n_eval == 0),
        "both_signed_accuracy": (n_both_signed / n_eval) if n_eval else None,
        "all_three_accuracy": (n_all_three / n_eval) if n_eval else None,
        "middle_accuracy": (n_mid_shift / n_eval) if n_eval else None,
        "action_diff_vs_zero_steps": n_action_diff_vs_zero,
    }


def _eval_dag_matched_recent_history(
    net: dict[str, Any],
    policy: list[int],
    base_feats: list[int],
    act_fn: Any = None,
) -> bool:
    if act_fn is None:
        act_fn = _make_action_cache(net, policy, base_feats)

    def _run(old_pol: int) -> tuple[bool, int]:
        h = [0] * net["rows"]
        for i in range(12):
            cue = 1 if (i % 2 == 0) else -1
            h = step_dag_net(net, h, EVIDENCE_SCALE * cue * (cue * old_pol))
        for i in range(2):
            cue = 1 if (i % 2 == 0) else -1
            h = step_dag_net(net, h, EVIDENCE_SCALE * cue * (-cue))
        for _ in range(4):
            h = step_dag_net(net, h, 0)
        a_pos = act_fn(h, 1)
        a_neg = act_fn(h, -1)
        ok_pos = (a_pos == GATHER) if old_pol > 0 else (a_pos != GATHER)
        ok_neg = (a_neg == GATHER) if old_pol < 0 else (a_neg != GATHER)
        return (ok_pos and ok_neg), a_pos

    ok_a, act_a = _run(1)
    ok_b, act_b = _run(-1)
    return bool(ok_a and ok_b and act_a != act_b)


def score_agent_rev02(
    agent: dict[str, Any],
    panel_pool: dict[str, Any],
    *,
    force_full: bool = False,
) -> dict[str, Any]:
    """Score one exported <=6-row agent against topology, expression, and REV-02."""
    net = _agent_dag_net(agent)
    policy = [int(v) for v in agent["native_policy_weights"]]
    base_feats = _agent_base_features(agent)
    rows = net["rows"]

    # Check 1: Discovery — non-silent input-coupled <=6-row topology whose state varies.
    h_pos = [0] * rows
    h_neg = [0] * rows
    for _ in range(max(1, rows)):
        h_pos = step_dag_net(net, h_pos, EVIDENCE_SCALE)
        h_neg = step_dag_net(net, h_neg, -EVIDENCE_SCALE)
    state_varies = (h_pos != h_neg) and (rows >= 1)
    discovery = bool(net["candidate_topology"] and state_varies)

    # Check 2: Expression — state difference changes native 7-action decision on some cue.
    expression_any = False
    expression_polarity_aligned = False
    blank_gap_1_retained = False
    blank_gap_6_retained = False
    if discovery:
        h_zero = [0] * rows
        cue_actions_pos = [native_action_for_cue(net, h_pos, policy, c, base_features=base_feats) for c in (-1, 0, 1)]
        cue_actions_neg = [native_action_for_cue(net, h_neg, policy, c, base_features=base_feats) for c in (-1, 0, 1)]
        cue_actions_zero = [native_action_for_cue(net, h_zero, policy, c, base_features=base_feats) for c in (-1, 0, 1)]
        if (
            [p["action"] for p in cue_actions_pos] != [p["action"] for p in cue_actions_neg]
            or [p["action"] for p in cue_actions_pos] != [p["action"] for p in cue_actions_zero]
            or [p["action"] for p in cue_actions_neg] != [p["action"] for p in cue_actions_zero]
        ):
            expression_any = True
        # Polarity-aligned expression: h_pos increases gather preference on +1/0 relative to h_neg,
        # OR shifts action(cue=0) to GATHER under h_pos and away from GATHER under h_neg.
        mid_pos, mid_neg = cue_actions_pos[1], cue_actions_neg[1]
        pos_pos, pos_neg = cue_actions_pos[2], cue_actions_neg[2]
        neg_pos, neg_neg = cue_actions_pos[0], cue_actions_neg[0]
        threshold_shift_ok = (
            mid_pos["action"] == GATHER and mid_neg["action"] != GATHER
            and pos_pos["action"] == GATHER and neg_neg["action"] != GATHER
        )
        anchor_reversal_ok = (
            pos_pos["action"] == GATHER and neg_pos["action"] != GATHER
            and neg_neg["action"] == GATHER and pos_neg["action"] != GATHER
        )
        margin_aligned = (
            (mid_pos["gather_margin"] > mid_neg["gather_margin"])
            and (
                (mid_pos["action"] != mid_neg["action"])
                or (pos_pos["action"] != pos_neg["action"])
                or (neg_pos["action"] != neg_neg["action"])
            )
        )
        expression_polarity_aligned = bool(threshold_shift_ok or anchor_reversal_ok or margin_aligned)
        # Blank retention check (1 blank vs 6 blanks — proves strict DAG decay!).
        hp1 = step_dag_net(net, h_pos, 0)
        hn1 = step_dag_net(net, h_neg, 0)
        blank_gap_1_retained = (hp1 != hn1)
        hp6, hn6 = h_pos[:], h_neg[:]
        for _ in range(6):
            hp6 = step_dag_net(net, hp6, 0)
            hn6 = step_dag_net(net, hn6, 0)
        blank_gap_6_retained = (hp6 != hn6)

    # Check 3: Full 6-family REV-02 held-out scoring (run when expressing or requested).
    families: dict[str, bool] = {f: False for f in _REV02_FAMILIES}
    unseen_inf_acc: float | None = None
    unseen_mid_acc: float | None = None
    rev02_evaluated = False
    if expression_any or force_full:
        rev02_evaluated = True
        seed = panel_pool["panel_seed"]
        act_fn = _make_action_cache(net, policy, base_feats)
        unr_fb = panel_pool.get("unseen_unrelated_fb")
        inf = _eval_dag_trace(net, policy, base_feats, panel_pool["unseen"]["steps"], feedback_arm="informative", seed=seed, act_fn=act_fn)
        unr = _eval_dag_trace(net, policy, base_feats, panel_pool["unseen"]["steps"], feedback_arm="unrelated", seed=seed, unr_fb=unr_fb, act_fn=act_fn)
        scr = _eval_dag_trace(net, policy, base_feats, panel_pool["unseen"]["steps"], feedback_arm="scrambled", seed=seed, act_fn=act_fn)
        omi = _eval_dag_trace(net, policy, base_feats, panel_pool["unseen"]["steps"], feedback_arm="omitted", seed=seed, act_fn=act_fn)
        unseen_inf_acc = inf["all_three_accuracy"]
        unseen_mid_acc = inf["middle_accuracy"]
        families["unseen_irregular"] = bool(
            not inf["abstained"]
            and inf["all_three_accuracy"] is not None and inf["all_three_accuracy"] >= 0.85
            and unr["all_three_accuracy"] is not None and inf["all_three_accuracy"] - unr["all_three_accuracy"] >= 0.25
            and scr["all_three_accuracy"] is not None and inf["all_three_accuracy"] - scr["all_three_accuracy"] >= 0.25
            and omi["all_three_accuracy"] is not None and inf["all_three_accuracy"] - omi["all_three_accuracy"] >= 0.25
        )
        st = _eval_dag_trace(net, policy, base_feats, panel_pool["steady"]["steps"], seed=seed, act_fn=act_fn)
        bl = _eval_dag_trace(net, policy, base_feats, panel_pool["blanks"]["steps"], seed=seed, act_fn=act_fn)
        families["steady_and_blanks"] = bool(
            (st["all_three_accuracy"] or 0.0) >= 0.90 and (bl["all_three_accuracy"] or 0.0) >= 0.90
        )
        parity_ok = True
        for p_steps in panel_pool["parity"].values():
            pr = _eval_dag_trace(net, policy, base_feats, p_steps, seed=seed, act_fn=act_fn)
            if (pr["all_three_accuracy"] or 0.0) < 0.90:
                parity_ok = False
                break
        families["mixed_parity_gaps"] = parity_ok
        rel = _eval_dag_trace(net, policy, base_feats, panel_pool["unseen"]["steps"], cue_relabel=True, seed=seed, act_fn=act_fn)
        families["cue_relabeling"] = bool(not rel["abstained"] and (rel["all_three_accuracy"] or 0.0) >= 0.85)
        families["matched_recent_history"] = _eval_dag_matched_recent_history(net, policy, base_feats, act_fn=act_fn)
        sham = _eval_dag_trace(net, policy, base_feats, panel_pool["unseen"]["steps"], intervention="sham", seed=seed, act_fn=act_fn)
        rst = _eval_dag_trace(net, policy, base_feats, panel_pool["unseen"]["steps"], intervention="reset", seed=seed, act_fn=act_fn)
        res = _eval_dag_trace(net, policy, base_feats, panel_pool["unseen"]["steps"], intervention="restoration", seed=seed, act_fn=act_fn)
        families["interventions"] = bool(
            sham["all_three_accuracy"] is not None
            and rst["all_three_accuracy"] is not None
            and res["all_three_accuracy"] is not None
            and sham["all_three_accuracy"] == unseen_inf_acc
            and res["all_three_accuracy"] == unseen_inf_acc
            and sham["all_three_accuracy"] >= 0.85
            and (sham["all_three_accuracy"] - rst["all_three_accuracy"]) >= 0.20
        )

    generalization = bool(rev02_evaluated and all(families.values()))
    return {
        "uid": int(agent["uid"]),
        "generation_depth": int(agent["generation_depth"]),
        "rows": rows,
        "has_sensory": net["has_sensory"],
        "has_edge": net["has_edge"],
        "has_motor_contrast": net["has_motor_contrast"],
        "circuit_depth": net["circuit_depth"],
        "max_blank_retention_ticks": net["max_blank_retention_ticks"],
        "discovery": discovery,
        "expression": expression_any,
        "expression_polarity_aligned": expression_polarity_aligned,
        "blank_gap_1_retained": blank_gap_1_retained,
        "blank_gap_6_retained": blank_gap_6_retained,
        "rev02_evaluated": rev02_evaluated,
        "rev02_families": families,
        "unseen_all_three_accuracy": unseen_inf_acc,
        "unseen_middle_accuracy": unseen_mid_acc,
        "generalization": generalization,
    }


# ---------------------------------------------------------------------------
# Statistical summaries (paired contrasts, exact Clopper-Pearson bounds)
# ---------------------------------------------------------------------------

def _mean_ci95_normal(vals: list[float]) -> dict[str, Any]:
    n = len(vals)
    if n == 0:
        return {"n": 0, "mean": None, "std": None, "ci95_low": None, "ci95_high": None}
    mean = sum(vals) / n
    if n == 1:
        return {"n": 1, "mean": mean, "std": 0.0, "ci95_low": mean, "ci95_high": mean}
    var = sum((x - mean) ** 2 for x in vals) / (n - 1)
    sd = math.sqrt(var)
    se = sd / math.sqrt(n)
    return {
        "n": n,
        "mean": mean,
        "std": sd,
        "ci95_low": mean - 1.96 * se,
        "ci95_high": mean + 1.96 * se,
    }


def paired_contrast(
    worlds_a: dict[int, dict[str, Any]],
    worlds_b: dict[int, dict[str, Any]],
    label: str,
) -> dict[str, Any]:
    """Origin-paired differences (``A - B``) across separated ecological metrics."""
    shared = sorted(set(worlds_a) & set(worlds_b))
    metrics = (
        "survived",
        "physical_ticks",
        "births",
        "max_gen_depth",
        "controller_mutations",
        "good_gather_rate",
        "net_energy",
        "net_intake_per_gather",
    )

    def _extract(w: dict[str, Any]) -> dict[str, float]:
        nonempty = w["good_gathers"] + w["bad_gathers"]
        return {
            "survived": 0.0 if w["extinct"] else 1.0,
            "physical_ticks": float(w["physical_ticks"]),
            "births": float(w["births"]),
            "max_gen_depth": float(w["max_gen_depth"]),
            "controller_mutations": float(w["controller_mutations"]),
            "good_gather_rate": (w["good_gathers"] / nonempty) if nonempty else 0.0,
            "net_energy": float(w["intake_sum"] - w["paid"]),
            "net_intake_per_gather": (w["intake_sum"] / nonempty) if nonempty else 0.0,
        }

    out_metrics: dict[str, Any] = {}
    for m in metrics:
        diffs = []
        wins = ties = losses = 0
        for o in shared:
            va = _extract(worlds_a[o])[m]
            vb = _extract(worlds_b[o])[m]
            d = va - vb
            diffs.append(d)
            if d > 0:
                wins += 1
            elif d < 0:
                losses += 1
            else:
                ties += 1
        st = _mean_ci95_normal(diffs)
        st.update({"wins": wins, "ties": ties, "losses": losses})
        out_metrics[m] = st
    return {"contrast": label, "paired_origins": len(shared), "metrics": out_metrics}


def _cp_rate(hits: int, assigned: int, missing: int = 0) -> dict[str, Any]:
    yb = yield_bounds.interval(hits, assigned, missing=missing)
    return {
        "hits": hits,
        "assigned": assigned,
        "missing": missing,
        "rate": hits / assigned,
        "ci95_two_sided": yb["interval"],
        "one_sided_upper_95": yb["one_sided_upper"],
        "yield_bounds": yb["yield_bounds"],
    }


def _identify_first_blocked(stage_counts: dict[str, int]) -> dict[str, Any]:
    first_zero: str | None = None
    prev_stage: str | None = None
    steepest: dict[str, Any] = {"from_stage": None, "to_stage": None, "drop_count": 0, "retention_fraction": 1.0}
    for stage in FUNNEL_STAGES:
        cnt = stage_counts[stage]
        if first_zero is None and cnt == 0:
            first_zero = stage
        if prev_stage is not None:
            prev_cnt = stage_counts[prev_stage]
            if prev_cnt > 0:
                drop = prev_cnt - cnt
                ret = cnt / prev_cnt
                if drop > steepest["drop_count"] or (drop == steepest["drop_count"] and ret < steepest["retention_fraction"]):
                    steepest = {
                        "from_stage": prev_stage,
                        "to_stage": stage,
                        "drop_count": drop,
                        "retention_fraction": ret,
                    }
        prev_stage = stage
    return {
        "first_zero_stage": first_zero,
        "steepest_drop": steepest,
    }


def _select_living_assay_candidates(
    worlds_by_arm: dict[str, dict[int, dict[str, Any]]],
    scored_agents_by_arm: dict[str, list[dict[str, Any]]],
    protected_set: set[int],
    *,
    n_promising: int = 4,
    n_random_protected: int = 4,
    prereg_seed: int = DEFAULT_PREREG_SEED,
) -> list[dict[str, Any]]:
    """Select promising AND random protected descendants (plus baseline/diagnostic refs)."""
    selected: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, int, int, int]] = set()

    def _add(arm: str, origin: int, tick: int, agent: dict[str, Any], score: dict[str, Any], stratum: str) -> None:
        key = (arm, origin, tick, int(agent["uid"]))
        if key in seen_keys:
            return
        seen_keys.add(key)
        selected.append({
            "arm": arm,
            "origin": origin,
            "tick": tick,
            "stratum": stratum,
            "protected_origin": (origin in protected_set),
            "diagnostic_only": arm_metadata(arm)["diagnostic_only"],
            "agent": agent,
            "pilot_score": {
                "discovery": score["discovery"],
                "expression": score["expression"],
                "expression_polarity_aligned": score["expression_polarity_aligned"],
                "rows": score["rows"],
                "circuit_depth": score["circuit_depth"],
            },
        })

    # Active promising descendants (prioritize polarity_aligned -> expression -> discovery -> depth -> energy).
    active_cands = [c for c in scored_agents_by_arm.get("active", []) if c["agent"]["generation_depth"] > 0]
    if not active_cands:
        active_cands = list(scored_agents_by_arm.get("active", []))
    active_cands.sort(
        key=lambda c: (
            -int(c["score"]["generalization"]),
            -int(c["score"]["expression_polarity_aligned"]),
            -int(c["score"]["expression"]),
            -int(c["score"]["discovery"]),
            -int(c["agent"]["generation_depth"]),
            -int(c["agent"]["physiology"]["energy"]),
            sha256(f"prom:{prereg_seed}:{c['origin']}:{c['tick']}:{c['agent']['uid']}".encode()).digest(),
        )
    )
    for c in active_cands[:n_promising]:
        _add("active", c["origin"], c["tick"], c["agent"], c["score"], "promising")

    # Random protected active descendants (unbiased non-cherry-picked sample).
    prot_cands = [
        c for c in scored_agents_by_arm.get("active", [])
        if c["origin"] in protected_set and c["tick"] > 0
    ]
    if not prot_cands:
        prot_cands = [c for c in scored_agents_by_arm.get("active", []) if c["origin"] in protected_set]
    prot_cands.sort(
        key=lambda c: sha256(f"rprot:{prereg_seed}:{c['origin']}:{c['tick']}:{c['agent']['uid']}".encode()).digest()
    )
    for c in prot_cands[:n_random_protected]:
        _add("active", c["origin"], c["tick"], c["agent"], c["score"], "random_protected")

    # One deterministic representative each from masked, uninformative, baseline, inactive, adaptive.
    for arm, stratum in (
        ("masked", "control_masked"),
        ("uninformative", "control_uninformative"),
        ("baseline", "control_baseline"),
        ("inactive", "diagnostic_inactive"),
        ("adaptive", "diagnostic_adaptive"),
    ):
        cands = [c for c in scored_agents_by_arm.get(arm, []) if c["tick"] > 0]
        if not cands:
            cands = list(scored_agents_by_arm.get(arm, []))
        if cands:
            cands.sort(
                key=lambda c: (
                    -int(c["agent"]["generation_depth"] > 0),
                    -int(c["tick"]),
                    sha256(f"ctrl:{prereg_seed}:{arm}:{c['origin']}:{c['agent']['uid']}".encode()).digest(),
                )
            )
            c = cands[0]
            _add(arm, c["origin"], c["tick"], c["agent"], c["score"], stratum)

    _ = worlds_by_arm
    return selected


# ---------------------------------------------------------------------------
# Main pilot execution & report builder
# ---------------------------------------------------------------------------

def run_pilot(
    *,
    n_origins: int = DEFAULT_N_ORIGINS,
    horizon_ticks: int = DEFAULT_HORIZON,
    sample_horizons: tuple[int, ...] | list[int] | None = None,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    backend: str = "cuda",
    batch_width: int = 128,
    dispatch_ticks: int = 64,
    workers: int = 1,
    ecology: dict[str, Any] | None = None,
    schedule: dict[str, Any] | None = None,
    base_origin: int = DEFAULT_ORIGIN_BASE,
    origin_stride: int = DEFAULT_ORIGIN_STRIDE,
    field_seed: int = DEFAULT_FIELD_SEED,
    schedule_seed: int = DEFAULT_SCHEDULE_SEED,
    prereg_seed: int = DEFAULT_PREREG_SEED,
    protected_fraction: float = DEFAULT_PROTECTED_FRACTION,
    include_diagnostics: bool = True,
    n_promising_assay: int = 4,
    n_random_protected_assay: int = 4,
    self_connections: bool = False,
    input_mode: str = "external_signed_evidence",
    growth_mode: str = "blank",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Execute the full evolutionary pilot and return ``(report, assay_subjects)``."""
    require(type(self_connections) is bool, "self_connections must be bool")
    require(input_mode in cp.INPUT_MODES, f"invalid input_mode {input_mode!r}")
    require(growth_mode in cp.GROWTH_MODES, f"invalid growth_mode {growth_mode!r}")
    in_meta = cp.input_mode_metadata(input_mode)
    t0 = time.perf_counter()
    origins = build_origin_ids(n_origins, base_origin=base_origin, stride=origin_stride)
    protected = select_protected_origins(
        origins,
        prereg_seed=prereg_seed,
        min_fraction=MIN_PROTECTED_FRACTION,
        target_fraction=protected_fraction,
    )
    protected_set = set(protected)
    eco_cfg = dict(DEFAULT_ECOLOGY)
    if ecology:
        eco_cfg.update(ecology)
    sched_cfg = dict(DEFAULT_SCHEDULE)
    if schedule:
        sched_cfg.update(schedule)
    if sample_horizons is None:
        if horizon_ticks == DEFAULT_HORIZON:
            sh = list(DEFAULT_SAMPLE_HORIZONS)
        else:
            pts = sorted({0, horizon_ticks // 4, horizon_ticks // 2, (3 * horizon_ticks) // 4, horizon_ticks})
            sh = [p for p in pts if 0 <= p <= horizon_ticks]
    else:
        sh = sorted({int(p) for p in sample_horizons if 0 <= int(p) <= horizon_ticks})
        if horizon_ticks not in sh:
            sh.append(horizon_ticks)

    # Audit the exact native V2 schedule for leakage before evaluating claims.
    req_evol = make_request(
        origins=origins,
        horizon_ticks=horizon_ticks,
        arms=list(EVOLVING_ARMS),
        rows=MAX_ROWS,
        init_rows=2,
        field_seed=field_seed,
        schedule_seed=schedule_seed,
        schedule=sched_cfg,
        ecology=eco_cfg,
        self_connections=self_connections,
        input_mode=input_mode,
        growth_mode=growth_mode,
        batch_width=min(batch_width, max(1, n_origins * len(EVOLVING_ARMS))),
        dispatch_ticks=min(dispatch_ticks, horizon_ticks),
        backend=backend,
        workers=workers,
        sample_horizons=sh,
        sample_size=sample_size,
    )
    sched_preview = preview_schedule(req_evol, ticks=min(horizon_ticks, 512))
    leakage = sched.audit_leakage([{"steps": sched_preview["steps"]}])
    toggle = sched.toggle_on_blank_accuracy(sched_preview["steps"])
    require(leakage["passed"], f"registered pilot schedule failed leakage audit: {leakage['leaked_pairs']}")

    # Run 1: strictly evolving arms (<=6 rows, zero diagnostic references inside population).
    evol_res = run_sixrow_campaign(req_evol)
    worlds_by_arm: dict[str, dict[int, dict[str, Any]]] = {a: {} for a in ALL_ARMS}
    for w in evol_res["worlds"]:
        require(w["diagnostic_only"] is False and w["inside_evolving_population"] is True,
                "evolving run unexpectedly contained diagnostic arm")
        worlds_by_arm[w["arm"]][w["origin"]] = w

    # Run 2: isolated diagnostic references (inactive, adaptive) outside evolving populations.
    diag_res: dict[str, Any] | None = None
    if include_diagnostics:
        req_diag = make_request(
            origins=origins,
            horizon_ticks=horizon_ticks,
            arms=list(DIAGNOSTIC_ARMS),
            rows=MAX_ROWS,
            init_rows=2,
            field_seed=field_seed,
            schedule_seed=schedule_seed,
            schedule=sched_cfg,
            ecology=eco_cfg,
            self_connections=self_connections,
            input_mode=input_mode,
            growth_mode=growth_mode,
            batch_width=min(batch_width, max(1, n_origins * len(DIAGNOSTIC_ARMS))),
            dispatch_ticks=min(dispatch_ticks, horizon_ticks),
            backend=backend,
            workers=workers,
            sample_horizons=sh,
            sample_size=sample_size,
        )
        diag_res = run_sixrow_campaign(req_diag)
        for w in diag_res["worlds"]:
            require(w["diagnostic_only"] is True and w["inside_evolving_population"] is False,
                    "diagnostic run missing isolation flags")
            worlds_by_arm[w["arm"]][w["origin"]] = w

    # Build shared REV-02 held-out panel pool (disjoint seed from runtime schedule).
    panel_pool = _build_rev02_panel_pool(panel_seed=prereg_seed % 1_000_000 + 77_001)

    # Score sampled founders & descendants across all arms and build 10-stage funnel.
    arms_present = list(EVOLVING_ARMS) + (list(DIAGNOSTIC_ARMS) if include_diagnostics else [])
    scored_agents_by_arm: dict[str, list[dict[str, Any]]] = {a: [] for a in arms_present}
    arm_summaries: dict[str, Any] = {}
    t_score = time.perf_counter()
    for arm in arms_present:
        per_origin_flags: dict[int, dict[str, bool]] = {}
        uncond_counts = Counter()
        rev02_subfam_hits = Counter()
        rev02_eval_count = 0
        polarity_aligned_origins = 0
        blank1_origins = 0
        blank6_origins = 0
        row_hist = Counter()
        survived_origins = 0
        alive_with_desc_origins = 0
        cond_expr_origins = 0
        cond_gen_origins = 0
        missing_count = 0

        births_list = []
        muts_ctrl_list = []
        muts_native_list = []
        max_depth_list = []
        phys_ticks_list = []
        good_rates = []
        net_energies = []
        both_markers_sum = 0
        both_fb_sum = 0
        multi_pol_sum = 0
        total_decisions = 0
        total_gathers = 0

        for o in origins:
            w = worlds_by_arm[arm][o]
            alive_end = not w["extinct"]
            if alive_end:
                survived_origins += 1
            births_list.append(w["births"])
            muts_ctrl_list.append(w["controller_mutations"])
            muts_native_list.append(w["native_mutations"])
            max_depth_list.append(w["max_gen_depth"])
            phys_ticks_list.append(w["physical_ticks"])
            nonempty = w["good_gathers"] + w["bad_gathers"]
            good_rates.append((w["good_gathers"] / nonempty) if nonempty else 0.0)
            net_energies.append(w["intake_sum"] - w["paid"])
            both_markers_sum += int(w["slots_both_markers"] > 0)
            both_fb_sum += int(w["slots_both_fb_signs"] > 0)
            multi_pol_sum += int(w["slots_multi_polarity"] > 0)
            total_decisions += w["decisions"]
            total_gathers += w["gathers"]

            # Inspect every snapshot for this origin/arm.
            o_disc = False
            o_expr = False
            o_pol_aligned = False
            o_blank1 = False
            o_blank6 = False
            o_trans = False
            o_ret = False
            o_gen = False
            o_has_term_desc = False
            est_ok = (w["births"] > 0) or (w["physical_ticks"] >= min(256, horizon_ticks))
            repro_ok = (w["births"] >= 1)
            mut_ok = (w["controller_mutations"] >= 1)

            for snap in w["snapshots"]:
                tick = int(snap["tick"])
                if tick == horizon_ticks and not snap["extinct"] and snap["sample_count"] > 0:
                    o_has_term_desc = True
                for agent in snap["samples"]:
                    r_val = int(agent["sixrow_weights"]["rows"])
                    require(0 <= r_val <= MAX_ROWS, f"agent row count violated <=6 constraint: {r_val}")
                    row_hist[str(r_val)] += 1
                    try:
                        sc = score_agent_rev02(agent, panel_pool)
                    except Exception:
                        missing_count += 1
                        continue
                    scored_agents_by_arm[arm].append({
                        "origin": o,
                        "tick": tick,
                        "agent": agent,
                        "score": sc,
                    })
                    if sc["rev02_evaluated"]:
                        rev02_eval_count += 1
                        for fn, ok in sc["rev02_families"].items():
                            if ok:
                                rev02_subfam_hits[fn] += 1
                    if sc["discovery"]:
                        o_disc = True
                    if sc["expression"]:
                        o_expr = True
                        if sc["expression_polarity_aligned"]:
                            o_pol_aligned = True
                        if sc["blank_gap_1_retained"]:
                            o_blank1 = True
                        if sc["blank_gap_6_retained"]:
                            o_blank6 = True
                        if int(agent["generation_depth"]) >= 2:
                            o_trans = True
                        if tick == horizon_ticks and alive_end:
                            o_ret = True
                    if sc["generalization"]:
                        o_gen = True

            # Paired physical benefit predicate (requires expression + beats masked & uninformative on net energy & ticks or survival).
            if arm == "active":
                wm = worlds_by_arm["masked"][o]
                wu = worlds_by_arm["uninformative"][o]
                e_a = w["intake_sum"] - w["paid"]
                e_m = wm["intake_sum"] - wm["paid"]
                e_u = wu["intake_sum"] - wu["paid"]
                benefit_ok = bool(o_pol_aligned and e_a > e_m and e_a > e_u and w["physical_ticks"] >= max(wm["physical_ticks"], wu["physical_ticks"]))
                benefit_raw = bool(e_a > e_m and e_a > e_u)
            else:
                wb = worlds_by_arm["baseline"][o]
                e_a = w["intake_sum"] - w["paid"]
                e_b = wb["intake_sum"] - wb["paid"]
                benefit_ok = bool(o_pol_aligned and e_a > e_b)
                benefit_raw = bool(e_a > e_b)

            if alive_end and o_has_term_desc:
                alive_with_desc_origins += 1
                if o_expr:
                    cond_expr_origins += 1
                if o_gen:
                    cond_gen_origins += 1
            if o_pol_aligned:
                polarity_aligned_origins += 1
            if o_blank1:
                blank1_origins += 1
            if o_blank6:
                blank6_origins += 1

            raw_flags = {
                "assignment": True,
                "establishment": est_ok,
                "reproduction": repro_ok,
                "mutation_opportunity": mut_ok,
                "discovery": o_disc,
                "expression": o_expr,
                "benefit": benefit_ok,
                "transmission": o_trans,
                "retention": o_ret,
                "generalization": o_gen,
            }
            for st_name, flag in raw_flags.items():
                if flag:
                    uncond_counts[st_name] += 1
            per_origin_flags[o] = raw_flags
            if benefit_raw:
                uncond_counts["benefit_unconditional_vs_controls"] += 1

        # Monotonically chained 10-stage funnel (stage k requires 1..k-1).
        chained_counts = {s: 0 for s in FUNNEL_STAGES}
        prot_chained_counts = {s: 0 for s in FUNNEL_STAGES}
        for o in origins:
            ok_so_far = True
            for s in FUNNEL_STAGES:
                ok_so_far = ok_so_far and per_origin_flags[o][s]
                if ok_so_far:
                    chained_counts[s] += 1
                    if o in protected_set:
                        prot_chained_counts[s] += 1

        funnel_cp = {s: _cp_rate(chained_counts[s], n_origins, missing=0) for s in FUNNEL_STAGES}
        prot_funnel_cp = {s: _cp_rate(prot_chained_counts[s], len(protected), missing=0) for s in FUNNEL_STAGES}
        # Generation time estimate: physical ticks * mean_alive_proxy / births, or horizon / max_depth.
        total_births = sum(births_list)
        total_phys_ticks = sum(phys_ticks_list)
        mean_gen_time_from_depth = (
            sum(w["physical_ticks"] / w["max_gen_depth"] for w in worlds_by_arm[arm].values() if w["max_gen_depth"] > 0)
            / max(1, sum(1 for w in worlds_by_arm[arm].values() if w["max_gen_depth"] > 0))
        )
        # Actual mutation opportunities per birth (controller edits per birth).
        total_ctrl_muts = sum(muts_ctrl_list)
        meta = arm_metadata(arm)
        arm_summaries[arm] = {
            "arm": arm,
            "diagnostic_only": meta["diagnostic_only"],
            "inside_evolving_population": meta["inside_evolving_population"],
            "assigned_origins": n_origins,
            "missing_agent_evaluations": missing_count,
            "unconditional_survival": _cp_rate(survived_origins, n_origins),
            "unconditional_generalization": _cp_rate(chained_counts["generalization"], n_origins),
            "conditional_capability": {
                "alive_with_terminal_sample": alive_with_desc_origins,
                "expression_given_alive": (cond_expr_origins / alive_with_desc_origins) if alive_with_desc_origins else None,
                "generalization_given_alive": (cond_gen_origins / alive_with_desc_origins) if alive_with_desc_origins else None,
                "expression_hits": cond_expr_origins,
                "generalization_hits": cond_gen_origins,
            },
            "exposure": {
                "origins_both_markers": both_markers_sum,
                "origins_both_feedback_signs": both_fb_sum,
                "origins_multi_polarity": multi_pol_sum,
                "mean_physical_ticks": total_phys_ticks / n_origins,
                "mean_decisions": total_decisions / n_origins,
                "mean_gathers": total_gathers / n_origins,
                "mean_births": total_births / n_origins,
                "mean_max_gen_depth": sum(max_depth_list) / n_origins,
                "origins_with_gen_depth_ge_1": sum(1 for d in max_depth_list if d >= 1),
                "origins_with_gen_depth_ge_2": sum(1 for d in max_depth_list if d >= 2),
                "max_observed_gen_depth": max(max_depth_list) if max_depth_list else 0,
                "mean_generation_time_ticks": mean_gen_time_from_depth if any(d > 0 for d in max_depth_list) else None,
                "mean_controller_mutations": total_ctrl_muts / n_origins,
                "mean_native_mutations": sum(muts_native_list) / n_origins,
                "controller_mutations_per_birth": (total_ctrl_muts / total_births) if total_births > 0 else None,
                "mean_good_gather_rate": sum(good_rates) / n_origins,
                "mean_net_energy": sum(net_energies) / n_origins,
                "sampled_agent_row_histogram": dict(sorted(row_hist.items())),
            },
            "funnel_chained": {s: chained_counts[s] for s in FUNNEL_STAGES},
            "funnel_chained_cp": funnel_cp,
            "funnel_unconditional_stage": {s: uncond_counts[s] for s in FUNNEL_STAGES},
            "benefit_unconditional_vs_controls": uncond_counts["benefit_unconditional_vs_controls"],
            "polarity_aligned_expression_origins": polarity_aligned_origins,
            "blank_gap_1_retained_origins": blank1_origins,
            "blank_gap_6_retained_origins": blank6_origins,
            "rev02_agents_evaluated": rev02_eval_count,
            "rev02_subfamily_agent_hits": {fn: rev02_subfam_hits[fn] for fn in _REV02_FAMILIES},
            "blocked_transition": _identify_first_blocked(chained_counts),
            "protected_subset": {
                "protected_origins": len(protected),
                "protected_fraction": len(protected) / n_origins,
                "survived": sum(1 for o in protected if not worlds_by_arm[arm][o]["extinct"]),
                "funnel_chained": {s: prot_chained_counts[s] for s in FUNNEL_STAGES},
                "funnel_chained_cp": prot_funnel_cp,
            },
        }
    scoring_seconds = time.perf_counter() - t_score

    # Paired contrasts strictly separating evolving comparisons from diagnostics.
    contrasts = {
        "active_vs_masked": paired_contrast(worlds_by_arm["active"], worlds_by_arm["masked"], "active - masked"),
        "active_vs_uninformative": paired_contrast(worlds_by_arm["active"], worlds_by_arm["uninformative"], "active - uninformative"),
        "active_vs_baseline": paired_contrast(worlds_by_arm["active"], worlds_by_arm["baseline"], "active - baseline"),
    }
    if include_diagnostics:
        contrasts["diagnostic_adaptive_vs_baseline"] = paired_contrast(
            worlds_by_arm["adaptive"], worlds_by_arm["baseline"], "adaptive(diag) - baseline"
        )
        contrasts["diagnostic_inactive_vs_baseline"] = paired_contrast(
            worlds_by_arm["inactive"], worlds_by_arm["baseline"], "inactive(diag) - baseline"
        )

    # Exact Clopper-Pearson zero-yield bound reference (e.g., 0/256 -> ~1.16% one-sided 95%).
    active_gen_hits = arm_summaries["active"]["funnel_chained"]["generalization"]
    yield_ref_0_256 = yield_bounds.interval(0, 256)

    # Analytical ecology stats confirming net-negative bad marker.
    u_base = float(eco_cfg["uptake_base"])
    p_bad = float(eco_cfg["p_bad"])
    adv_bad = eco_cal.gather_advantage_over_rest(u_base, p_bad)
    p_be = eco_cal.breakeven_spoilage_prob(u_base)
    require(adv_bad < 0.0, f"pilot ecology must be net-negative on bad marker, got {adv_bad}")

    # Item 3: Enforce positive-control representability against this arm's exact architecture/input.
    paired_representable_controls: list[dict[str, Any]] = []
    external_diagnostic_refs: list[dict[str, Any]] = []
    candidate_controls = [
        cp.native_energy_diff_2row_control(),
        cp.native_energy_selfloop_1row_control(),
        {
            "name": "ref_sixrow_selfloop_positive_1row",
            "rows": 1,
            "strand_a": [1, 0, 0, 0, 0, 0, 0, 1, 0, 1],
            "strand_a_size": 1,
            "strand_b": [0] * 10,
            "strand_b_size": 1,
            "input_mode": "external_signed_evidence",
            "self_connections_required": True,
            "externally_supplied_computation": True,
            "native_sensors_unchanged": False,
            "uses_external_cue_product": True,
            "uses_native_controller_action": True,
            "uses_external_tables": False,
        },
    ]
    for ctrl in candidate_controls:
        try:
            rep = cp.validate_positive_control(
                ctrl,
                self_connections=self_connections,
                input_mode=input_mode,
                max_rows=MAX_ROWS,
            )
            paired_representable_controls.append({
                "name": ctrl["name"],
                "representable_by_evolving_arm": True,
                "representability": rep,
            })
        except ValueError as exc:
            external_diagnostic_refs.append({
                "name": ctrl["name"],
                "representable_by_evolving_arm": False,
                "diagnostic_only": True,
                "reason": str(exc),
                "input_mode": ctrl["input_mode"],
                "self_connections_required": ctrl["self_connections_required"],
            })
    if include_diagnostics:
        for d_arm in DIAGNOSTIC_ARMS:
            external_diagnostic_refs.append({
                "name": f"arm_{d_arm}",
                "representable_by_evolving_arm": False,
                "diagnostic_only": True,
                "reason": (
                    "Isolated diagnostic adaptive ref_pol rule outside evolving mem::Net"
                    if d_arm == "adaptive"
                    else "Isolated diagnostic inactive arm (zero readout override)"
                ),
            })

    # Honest status labels (Item 2 corrected interpretation — never overclaim!).
    active_gen_rate = active_gen_hits / n_origins
    active_vs_masked_surv = contrasts["active_vs_masked"]["metrics"]["survived"]["mean"]
    active_vs_masked_good = contrasts["active_vs_masked"]["metrics"]["good_gather_rate"]["mean"]
    tested_self_loops = bool(self_connections)
    claims = {
        "spontaneous_sixrow_generalization_observed": {
            "status": "observed" if active_gen_hits > 0 else "unresolved",
            "detail": (
                f"{active_gen_hits}/{n_origins} active origins passed full 6-family REV-02 generalization "
                f"(95% one-sided upper bound = {arm_summaries['active']['funnel_chained_cp']['generalization']['one_sided_upper_95']:.6f}). "
                f"self_connections={self_connections}, input_mode={input_mode!r}. "
                + (
                    "Because self_connections=False (strictly j < i) and input_mode used external cue*obs_fb, "
                    "this pilot did NOT test evolvable self-connections within 6 rows and MUST NOT be interpreted "
                    "as showing 6-row evolution fails when self-connections are evolvable."
                    if not tested_self_loops
                    else "Zero hits cannot rule out rare rates below the upper bound."
                )
            ),
        },
        "dag_multi_blank_retention_possible": {
            "status": "falsified" if not tested_self_loops else "unresolved",
            "detail": (
                "Strictly lower-triangular mem::Net (j < i, self_connections=False, max rows=6) deterministically "
                "decays to 0 after <= 5 consecutive blank ticks. This applies ONLY to the self-connection-free "
                "j < i topology, NOT to 6-row controllers with evolvable diagonal self-connections (j <= i)."
                if not tested_self_loops
                else "self_connections=True (j <= i) enables persistent diagonal state; see lag7 counters."
            ),
        },
        "evolvable_self_connections_tested_in_pilot": {
            "status": "observed" if tested_self_loops else "unresolved",
            "detail": (
                "self_connections=True was enabled in this run."
                if tested_self_loops
                else (
                    "self_connections=False (j < i). The Wave 2 256-origin pilot did NOT test evolvable "
                    "self-connections within 6 rows; diagnostic references (ref_sixrow_selfloop_positive_1row "
                    "with j <= i and adaptive with ref_pol) had capabilities outside the evolving arm."
                )
            ),
        },
        "active_survival_edge_over_masked": {
            "status": (
                "observed"
                if (active_vs_masked_surv is not None and active_vs_masked_surv > 0.05
                    and contrasts["active_vs_masked"]["metrics"]["survived"]["ci95_low"] > 0.0)
                else "unresolved"
            ),
            "detail": (
                f"paired active - masked survival delta = {active_vs_masked_surv:.4f}, "
                f"good_gather_rate delta = {active_vs_masked_good:.4f}"
            ),
        },
        "ecology_rewards_polarity_tracking": {
            "status": (
                "observed"
                if include_diagnostics
                and input_mode == "external_signed_evidence"
                and contrasts["diagnostic_adaptive_vs_baseline"]["metrics"]["births"]["mean"] > 0
                and contrasts["diagnostic_adaptive_vs_baseline"]["metrics"]["survived"]["mean"] > 0
                else "unresolved"
            ),
            "detail": (
                f"bad-marker gather-minus-rest = {adv_bad:+.2f} (breakeven p_bad = {p_be:.4f}); "
                "adaptive is diagnostic_only outside evolving populations."
            ),
        },
    }

    interpretation = {
        "topology_tested": "j<=i" if tested_self_loops else "j<i",
        "self_connections_enabled": tested_self_loops,
        "tested_evolvable_self_connections": tested_self_loops,
        "input_mode": input_mode,
        "externally_supplied_computation": in_meta["externally_supplied_computation"],
        "native_sensors_unchanged": in_meta["native_sensors_unchanged"],
        "external_computation": (
            rev02.EXTERNAL_SIGNED_COMPUTATION if in_meta["externally_supplied_computation"] else None
        ),
        "diagnostic_reference_capability_gap": (
            "In Wave 2 (self_connections=False, input_mode='external_signed_evidence'), evolving arms used "
            "strictly lower-triangular j < i networks lacking self-connections, whereas the diagnostic "
            "references ref_sixrow_selfloop_positive_1row (j <= i self-loop) and adaptive (persistent ref_pol) "
            "could use self-connections / persistent state."
        ),
        "does_not_show_sixrow_evolution_fails_with_self_connections": True,
        "summary": (
            "This pilot evolved on j < i networks lacking self-connections and MUST NOT be interpreted "
            "as showing that 6-row evolution fails when self-connections are evolvable."
            if not tested_self_loops
            else "This run enabled evolvable diagonal self-connections (j <= i) within <= 6 rows."
        ),
    }

    # Select descendants for P2 living controlled-exposure assays.
    assay_subjects = _select_living_assay_candidates(
        worlds_by_arm,
        scored_agents_by_arm,
        protected_set,
        n_promising=n_promising_assay,
        n_random_protected=n_random_protected_assay,
        prereg_seed=prereg_seed,
    )

    total_wall = time.perf_counter() - t0
    scientific_body: dict[str, Any] = {
        "schema": SCHEMA,
        "execution_authority": False,
        "experimental_status": "unqualified",
        "erg_commissioned": False,
        "max_rows": MAX_ROWS,
        "self_connections": tested_self_loops,
        "input_mode": input_mode,
        "growth_mode": growth_mode,
        "externally_supplied_computation": in_meta["externally_supplied_computation"],
        "native_sensors_unchanged": in_meta["native_sensors_unchanged"],
        "architecture_note": (
            "Evolving controllers use opt-in j <= i diagonal self-connections within <= 6 rows "
            "(matching experience/duplication/recurrence)."
            if tested_self_loops
            else (
                "Evolving controllers use strictly lower-triangular j < i mem::Net "
                "(zero self-loops, max delay depth 5 ticks, zero 96B tables). "
                "This does NOT test evolvable self-connections within 6 rows."
            )
        ),
        "interpretation": interpretation,
        "paired_representable_positive_controls": paired_representable_controls,
        "external_diagnostic_references": external_diagnostic_refs,
        "design": {
            "n_origins": n_origins,
            "base_origin": base_origin,
            "origin_stride": origin_stride,
            "field_seed": field_seed,
            "schedule_seed": schedule_seed,
            "prereg_seed": prereg_seed,
            "horizon_ticks": horizon_ticks,
            "sample_horizons": sh,
            "sample_size": sample_size,
            "self_connections": tested_self_loops,
            "input_mode": input_mode,
            "growth_mode": growth_mode,
            "protected_origins_count": len(protected),
            "protected_fraction": len(protected) / n_origins,
            "min_protected_fraction_required": MIN_PROTECTED_FRACTION,
            "protected_origins_sha256": digest(protected),
            "evolving_arms": list(EVOLVING_ARMS),
            "diagnostic_arms": list(DIAGNOSTIC_ARMS) if include_diagnostics else [],
            "schedule": sched_cfg,
            "ecology": eco_cfg,
            "ecology_analytical": {
                "breakeven_p_bad": p_be,
                "gather_adv_bad_marker": adv_bad,
                "gather_adv_marginal": eco_cal.gather_advantage_over_rest(u_base, 0.5 * p_bad),
                "bad_marker_net_negative": True,
            },
        },
        "schedule_audit": {
            "preview_ticks": sched_preview["ticks"],
            "leakage_audit_passed": leakage["passed"],
            "leakage_audit_leaked_pairs": leakage["leaked_pairs"],
            "toggle_on_blank_accuracy": toggle["accuracy"],
            "toggle_on_blank_shortcut_detected": toggle["shortcut_detected"],
        },
        "scientific_provenance": {
            "evolving_source_sha256": evol_res["source_sha256"],
            "evolving_semantic_sha256": evol_res["semantic_sha256"],
            "evolving_scientific_sha256": evol_res["scientific_sha256"],
            "evolving_physical_world_ticks": evol_res["physical_world_ticks"],
            "diagnostic_scientific_sha256": diag_res["scientific_sha256"] if diag_res else None,
            "diagnostic_physical_world_ticks": diag_res["physical_world_ticks"] if diag_res else 0,
        },
        "funnel_stages": list(FUNNEL_STAGES),
        "arms": arm_summaries,
        "paired_contrasts": contrasts,
        "reference_bounds": {
            "zero_of_256_one_sided_upper_95": yield_ref_0_256["one_sided_upper"],
            "zero_of_256_two_sided_ci95": yield_ref_0_256["interval"],
        },
        "claims": claims,
        "assay_selection_summary": [
            {
                "arm": s["arm"],
                "origin": s["origin"],
                "tick": s["tick"],
                "uid": int(s["agent"]["uid"]),
                "generation_depth": int(s["agent"]["generation_depth"]),
                "stratum": s["stratum"],
                "protected_origin": s["protected_origin"],
                "diagnostic_only": s["diagnostic_only"],
                "rows": s["pilot_score"]["rows"],
                "discovery": s["pilot_score"]["discovery"],
                "expression": s["pilot_score"]["expression"],
                "expression_polarity_aligned": s["pilot_score"]["expression_polarity_aligned"],
            }
            for s in assay_subjects
        ],
    }
    _ = active_gen_rate
    sci_hash = digest(scientific_body)
    exec_meta = {
        "backend": backend,
        "workers": workers,
        "evolving_build_sha256": evol_res["build_sha256"],
        "evolving_wall_seconds": evol_res["seconds"]["wall"],
        "evolving_kernel_seconds": evol_res["seconds"]["execution"],
        "evolving_world_ticks_per_second": evol_res["world_ticks_per_second"],
        "diagnostic_wall_seconds": diag_res["seconds"]["wall"] if diag_res else 0.0,
        "offline_scoring_seconds": scoring_seconds,
        "total_wall_seconds": total_wall,
        "timing_excluded_from_scientific_sha256": True,
    }
    report: dict[str, Any] = {
        **scientific_body,
        "scientific_sha256": sci_hash,
        "sha256": sci_hash,
        "execution_metadata": exec_meta,
        "execution_metadata_sha256": digest(exec_meta),
    }
    return report, assay_subjects


# ---------------------------------------------------------------------------
# Item 4: Opt-in isolated native-energy self-connection comparison runner
# ---------------------------------------------------------------------------

def run_self_connection_comparison(
    *,
    n_origins: int = 64,
    horizon_ticks: int = 1024,
    backend: str = "cuda",
    batch_width: int = 64,
    dispatch_ticks: int = 64,
    workers: int = 1,
    parity_origins: int = 2,
    parity_ticks: int = 128,
    input_mode: str = "native_energy",
    growth_mode: str = "silent_copy",
    base_origin: int = 1_400_000_009,
    origin_stride: int = DEFAULT_ORIGIN_STRIDE,
    field_seed: int = DEFAULT_FIELD_SEED,
    schedule_seed: int = DEFAULT_SCHEDULE_SEED,
    ecology: dict[str, Any] | None = None,
    schedule: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare ``self_connections=False`` vs ``True`` under unchanged native energy input."""
    require(
        input_mode == "native_energy",
        "self-connection comparison MUST use input_mode='native_energy' to stay isolated from sensor/motor changes",
    )
    require(growth_mode in cp.GROWTH_MODES, f"invalid growth_mode {growth_mode!r}")
    require(1 <= parity_origins <= n_origins, "parity_origins must be in [1, n_origins]")
    require(1 <= parity_ticks <= horizon_ticks, "parity_ticks must be in [1, horizon_ticks]")
    t0 = time.perf_counter()
    origins = build_origin_ids(n_origins, base_origin=base_origin, stride=origin_stride)
    eco_cfg = dict(DEFAULT_ECOLOGY)
    if ecology:
        eco_cfg.update(ecology)
    sched_cfg = dict(DEFAULT_SCHEDULE)
    if schedule:
        sched_cfg.update(schedule)

    arm_results: dict[str, dict[str, Any]] = {}
    parity_checks: dict[str, dict[str, Any]] = {}
    control_checks: dict[str, dict[str, Any]] = {}
    worlds_map: dict[bool, dict[int, dict[str, Any]]] = {}
    exec_timings: dict[str, Any] = {}

    for sc_flag in (False, True):
        key = "self_connections_true" if sc_flag else "self_connections_false"
        req = make_request(
            origins=origins,
            horizon_ticks=horizon_ticks,
            arms=["active"],
            rows=MAX_ROWS,
            init_rows=2,
            field_seed=field_seed,
            schedule_seed=schedule_seed,
            schedule=sched_cfg,
            ecology=eco_cfg,
            self_connections=sc_flag,
            input_mode="native_energy",
            growth_mode=growth_mode,
            batch_width=min(batch_width, max(1, n_origins)),
            dispatch_ticks=min(dispatch_ticks, horizon_ticks),
            backend=backend,
            workers=workers,
            sample_horizons=[0, horizon_ticks],
            sample_size=2,
        )
        res = run_sixrow_campaign(req)
        require(res["externally_supplied_computation"] is False, "must have zero external computation")
        require(res["native_sensors_unchanged"] is True, "native sensors must stay unchanged")
        worlds = res["worlds"]
        worlds_map[sc_flag] = {int(w["origin"]): w for w in worlds}

        # Aggregate self-connection and lag-7 counterfactual diagnostics.
        diag_agents = sum(int(w["diag_nonzero_agents"]) for w in worlds)
        diag_copies = sum(int(w["diag_copies"]) for w in worlds)
        growth_elig = sum(int(w["growth_eligible"]) for w in worlds)
        diag_pos = sum(int(w["diag_pos_edges"]) for w in worlds)
        diag_neg = sum(int(w["diag_neg_edges"]) for w in worlds)
        lag7_probes = sum(int(w["lag7_probes"]) for w in worlds)
        lag7_h = sum(int(w["lag7_hidden_delta"]) for w in worlds)
        lag7_s = sum(int(w["lag7_score_delta"]) for w in worlds)
        lag7_a = sum(int(w["lag7_action_delta"]) for w in worlds)
        origins_diag = sum(1 for w in worlds if int(w["diag_nonzero_agents"]) > 0)
        origins_lag7_h = sum(1 for w in worlds if int(w["lag7_hidden_delta"]) > 0)
        origins_lag7_a = sum(1 for w in worlds if int(w["lag7_action_delta"]) > 0)
        survived = sum(1 for w in worlds if not w["extinct"])
        if not sc_flag:
            require(
                diag_agents == 0 and diag_copies == 0 and lag7_h == 0 and lag7_s == 0 and lag7_a == 0,
                "self_connections=False must have strictly zero diagonal loops and lag-7 deltas",
            )
        arm_results[key] = {
            "self_connections": sc_flag,
            "architecture": "j<=i" if sc_flag else "j<i",
            "input_mode": "native_energy",
            "growth_mode": growth_mode,
            "externally_supplied_computation": False,
            "native_sensors_unchanged": True,
            "scientific_sha256": res["scientific_sha256"],
            "semantic_sha256": res["semantic_sha256"],
            "n_origins": n_origins,
            "survived": survived,
            "survival_cp": _cp_rate(survived, n_origins),
            "physical_world_ticks": int(res["physical_world_ticks"]),
            "mean_physical_ticks": sum(int(w["physical_ticks"]) for w in worlds) / n_origins,
            "mean_births": sum(int(w["births"]) for w in worlds) / n_origins,
            "mean_good_gather_rate": sum(
                (w["good_gathers"] / (w["good_gathers"] + w["bad_gathers"]))
                if (w["good_gathers"] + w["bad_gathers"]) else 0.0
                for w in worlds
            ) / n_origins,
            "mean_net_energy": sum(int(w["intake_sum"] - w["paid"]) for w in worlds) / n_origins,
            "growth_eligible": growth_elig,
            "diag_copies": diag_copies,
            "diag_nonzero_agents": diag_agents,
            "diag_pos_edges": diag_pos,
            "diag_neg_edges": diag_neg,
            "origins_with_diag_nonzero": origins_diag,
            "lag7_probes": lag7_probes,
            "lag7_hidden_delta": lag7_h,
            "lag7_score_delta": lag7_s,
            "lag7_action_delta": lag7_a,
            "origins_with_lag7_hidden_delta": origins_lag7_h,
            "origins_with_lag7_action_delta": origins_lag7_a,
        }
        exec_timings[key] = {
            "backend": backend,
            "build_sha256": res["build_sha256"],
            "wall_seconds": res["seconds"]["wall"],
            "kernel_seconds": res["seconds"]["execution"],
            "world_ticks_per_second": res["world_ticks_per_second"],
        }

        # CPU vs CUDA exact parity subset verification.
        p_origins = origins[:parity_origins]
        if backend == "cuda":
            p_req_cuda = make_request(
                origins=p_origins, horizon_ticks=parity_ticks, arms=["active"], rows=MAX_ROWS, init_rows=2,
                field_seed=field_seed, schedule_seed=schedule_seed, schedule=sched_cfg, ecology=eco_cfg,
                self_connections=sc_flag, input_mode="native_energy", growth_mode=growth_mode,
                batch_width=parity_origins, dispatch_ticks=min(dispatch_ticks, parity_ticks),
                backend="cuda", workers=1, sample_horizons=[0, parity_ticks], sample_size=2,
            )
            p_req_cpu = make_request(
                origins=p_origins, horizon_ticks=parity_ticks, arms=["active"], rows=MAX_ROWS, init_rows=2,
                field_seed=field_seed, schedule_seed=schedule_seed, schedule=sched_cfg, ecology=eco_cfg,
                self_connections=sc_flag, input_mode="native_energy", growth_mode=growth_mode,
                batch_width=parity_origins, dispatch_ticks=min(dispatch_ticks, parity_ticks),
                backend="cpu", workers=1, sample_horizons=[0, parity_ticks], sample_size=2,
            )
            pr_cuda = run_sixrow_campaign(p_req_cuda)
            pr_cpu = run_sixrow_campaign(p_req_cpu)
            exact = pr_cuda["scientific_sha256"] == pr_cpu["scientific_sha256"]
            require(exact, f"CPU vs CUDA parity mismatch for {key}")
            parity_checks[key] = {
                "checked": True,
                "parity_origins": parity_origins,
                "parity_ticks": parity_ticks,
                "exact_parity": exact,
                "scientific_sha256": pr_cuda["scientific_sha256"],
            }
        else:
            parity_checks[key] = {"checked": False, "reason": "backend!=cuda"}

        # Native representable positive-control verification (Item 3).
        if not sc_flag:
            c2 = cp.native_energy_diff_2row_control()
            ev_rise = sr.evaluate_native_positive_control(
                c2, self_connections=False, input_mode="native_energy",
                readings=c2["rising_readings"], prefix_h=c2["prefix_h"],
                native_scores=[0] * 7,
            )
            ev_fall = sr.evaluate_native_positive_control(
                c2, self_connections=False, input_mode="native_energy",
                readings=c2["falling_readings"], prefix_h=c2["prefix_h"],
                native_scores=[0] * 7,
            )
            ev_l7 = sr.evaluate_native_positive_control(
                c2, self_connections=False, input_mode="native_energy",
                readings=c2["lag7_readings"], prefix_h=c2["lag7_prefix_h"],
                replace_lag=7, replacement=c2["lag7_readings"][1],
                origin=2936007318,
            )
            require(ev_rise["diag"] == [0, 0] and ev_rise["factual_h"] == [25, 3], "2-row rising state failed")
            require(ev_fall["factual_h"] == [22, -3], "2-row falling state failed")
            require(ev_rise["factual_action"] == c2["expected_rising_action"], "2-row rising control failed")
            require(ev_fall["factual_action"] == c2["expected_falling_action"], "2-row falling control failed")
            require(ev_l7["used_native_controller_action"] is True and ev_l7["native_features"][8] == -16,
                    "lag-7 control must use unchanged native controller_action and scent feature[8]")
            require(ev_l7["hidden_delta"] is False, "j < i control must have zero lag-7 hidden delta")
            # Confirm 1-row self-loop control is rejected under self_connections=False!
            rejected = False
            try:
                cp.validate_positive_control(
                    cp.native_energy_selfloop_1row_control(),
                    self_connections=False, input_mode="native_energy",
                )
            except ValueError:
                rejected = True
            require(rejected, "self-loop witness must be rejected under self_connections=False")
            control_checks[key] = {
                "paired_representable_control": c2["name"],
                "rising_h": ev_rise["factual_h"],
                "falling_h": ev_fall["factual_h"],
                "rising_action": ev_rise["factual_action"],
                "falling_action": ev_fall["factual_action"],
                "lag7_hidden_delta": ev_l7["hidden_delta"],
                "lag7_native_feature_8": ev_l7["native_features"][8],
                "selfloop_witness_rejected_as_external_diagnostic": rejected,
            }
        else:
            c1 = cp.native_energy_selfloop_1row_control()
            ev_l7 = sr.evaluate_native_positive_control(
                c1, self_connections=True, input_mode="native_energy",
                readings=c1["lag7_readings"], prefix_h=c1["prefix_h"],
                replace_lag=7, replacement=c1["lag7_readings"][1],
                native_scores=c1["captured_native_scores"],
            )
            require(ev_l7["hidden_delta"] is True, "self-loop witness must show lag-7 hidden delta under True")
            require(ev_l7["factual_h"] == c1["expected_factual_h"], "unexpected self-loop factual_h")
            require(ev_l7["altered_h"] == c1["expected_altered_h"], "unexpected self-loop altered_h")
            control_checks[key] = {
                "paired_representable_control": c1["name"],
                "factual_h": ev_l7["factual_h"],
                "altered_h": ev_l7["altered_h"],
                "factual_action": ev_l7["factual_action"],
                "altered_action": ev_l7["altered_action"],
                "lag7_hidden_delta": ev_l7["hidden_delta"],
            }

    contrast = paired_contrast(worlds_map[True], worlds_map[False], "self_connections_true - self_connections_false")
    scientific_body: dict[str, Any] = {
        "schema": "eiel.sixrow_self_connection_comparison.v1",
        "execution_authority": False,
        "experimental_status": "unqualified",
        "erg_commissioned": False,
        "max_rows": MAX_ROWS,
        "input_mode": "native_energy",
        "growth_mode": growth_mode,
        "externally_supplied_computation": False,
        "native_sensors_unchanged": True,
        "isolated_intervention": "self_connections False (j<i) vs True (j<=i) only; sensors/motor/readout unchanged",
        "design": {
            "n_origins": n_origins,
            "base_origin": base_origin,
            "origin_stride": origin_stride,
            "field_seed": field_seed,
            "schedule_seed": schedule_seed,
            "horizon_ticks": horizon_ticks,
            "growth_mode": growth_mode,
            "ecology": eco_cfg,
            "schedule": sched_cfg,
        },
        "arms": arm_results,
        "paired_contrast": contrast,
        "cpu_cuda_parity": parity_checks,
        "positive_control_checks": control_checks,
    }
    sci_hash = digest(scientific_body)
    exec_meta = {
        "backend": backend,
        "arms": exec_timings,
        "total_wall_seconds": time.perf_counter() - t0,
        "timing_excluded_from_scientific_sha256": True,
    }
    return {
        **scientific_body,
        "scientific_sha256": sci_hash,
        "sha256": sci_hash,
        "execution_metadata": exec_meta,
        "execution_metadata_sha256": digest(exec_meta),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run P2 256-origin <=6-row evolutionary pilot (+ living assays / Item 4 comparison).")
    parser.add_argument("--origins", type=int, default=DEFAULT_N_ORIGINS)
    parser.add_argument("--horizon", type=int, default=DEFAULT_HORIZON)
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--batch-width", type=int, default=128)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--sample-size", type=int, default=DEFAULT_SAMPLE_SIZE)
    parser.add_argument("--with-living-assay", action="store_true")
    parser.add_argument("--self-connection-comparison", action="store_true")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output path (avoid leaving files on /).")
    args = parser.parse_args()

    if args.self_connection_comparison:
        payload: dict[str, Any] = {
            "self_connection_comparison": run_self_connection_comparison(
                n_origins=args.origins,
                horizon_ticks=args.horizon,
                backend=args.backend,
                batch_width=args.batch_width,
                workers=args.workers,
            )
        }
    else:
        report, subjects = run_pilot(
            n_origins=args.origins,
            horizon_ticks=args.horizon,
            sample_size=args.sample_size,
            backend=args.backend,
            batch_width=args.batch_width,
            workers=args.workers,
        )
        payload = {"pilot": report}
        if args.with_living_assay:
            from .living_assay import run_living_assay_suite

            payload["living_assay"] = run_living_assay_suite(subjects)
    text = json.dumps(payload, indent=2, sort_keys=True)
    if args.out is not None:
        args.out.write_text(text, encoding="utf-8")
    else:
        print(text)


if __name__ == "__main__":
    main()
