"""Step 5: Native <=6-row confidence study using end-of-tick energy ONLY.

Evaluates actual evolved ``self_connections=True`` vs ``self_connections=False``
descendants (sampled across surviving, random protected, and extinct origins)
alongside four native-representable ``<= 6``-row diagnostic baselines:

  - ``native_2row_energy_diff``      (rows=2, j < i,  diag=[0, 0])
  - ``native_1row_diag_accumulator`` (rows=1, j <= i, diag=[+1])
  - ``native_1row_diag_alternator``  (rows=1, j <= i, diag=[-1])
  - ``native_multi_row_hysteresis``  (rows=6, j <= i, diag=[0, 0, 0, 0, 0, +1],
                                      exact 3-tick CIC sliding energy-delta sum)

HARD SAFETY AND SCIENTIFIC BOUNDARIES:
  - Strictly ``1 <= rows <= 6`` computational rows (zero external tables,
    zero hidden layers, zero execution authority).
  - Strictly ``input_mode="native_energy"``: end-of-tick integer energy ONLY
    (``externally_supplied_computation=False``, ``native_sensors_unchanged=True``,
    ZERO ``x = 127 * cue * obs_fb``, ZERO ``features[8] = 16 * cue`` override,
    ZERO programmed confidence formulas inside evolving populations).
  - Every constructed baseline is strictly tagged
    ``classification="diagnostic_only"``, ``inside_evolving_population=False``,
    ``evolved_through_selection=False``, and validated via
    ``examples.research.duet.sixrow.contract.validate_positive_control``.
  - Never claims confidence, learning, or intelligence unless evolved organisms
    demonstrate non-trivial glitch resistance, reversal sensitivity, and
    physical foraging benefit strictly beyond constant/parity artifacts and
    ``self_connections=False`` controls.
  - Deterministic ``scientific_sha256`` strictly excludes ``execution_metadata``.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from random import Random
import statistics
import time
from typing import Any

from examples.research.duet.sixrow import contract as sixrow_contract

from . import yield_bounds
from .records import digest, integer, require

SCHEMA = "eimf.native-sixrow-confidence.v1"
CLASSIFICATION_DIAGNOSTIC = "diagnostic_only"
CLASSIFICATION_EVOLVED = "evolved_descendant"
MAX_ROWS = sixrow_contract.MAX_ROWS
OFFSETS = sixrow_contract.OFFSETS
STATE_CLIP = 1023
GAIN = 96
REST = 0
MOVE_ACTIONS = (1, 2, 3, 4)
GATHER = 5
OTHER = 6
DEFAULT_PANELS = 128
DEFAULT_BASE_SEED = 2026122905
REGIMES = (
    "repeated_consistent",
    "single_contradiction",
    "sustained_contradiction",
    "costly_foraging",
)
BASELINE_NAMES = (
    "native_2row_energy_diff",
    "native_1row_diag_accumulator",
    "native_1row_diag_alternator",
    "native_multi_row_hysteresis",
)
MIN_PANELS = 100
RESIST_WINDOW_AFTER_GLITCH = 5
REVERSAL_WINDOW_AFTER_SWITCH = 12
REVERSAL_HOLD_TICKS = 3


def _sign(value: int) -> int:
    return (1 if value > 0 else 0) - (1 if value < 0 else 0)


def _clip_state(value: int) -> int:
    if value > STATE_CLIP:
        return STATE_CLIP
    if value < -STATE_CLIP:
        return -STATE_CLIP
    return value


def _clamp_i8(value: int) -> int:
    if value > 127:
        return 127
    if value < -128:
        return -128
    return value


def _c_div(num: int, den: int) -> int:
    """Integer division truncating toward zero (matching C/CUDA ``/``)."""
    return int(num / den) if num < 0 else (num // den)


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _std(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    m = _mean(values)
    return math.sqrt(sum((v - m) ** 2 for v in values) / (len(values) - 1))


def _median(values: list[float]) -> float | None:
    return float(statistics.median(values)) if values else None


def _neutral_native_policy_weights() -> list[int]:
    """Neutral W32 7x16 policy favoring REST(0) and GATHER(5) equally before offsets.

    Uses only native bias ``features[0]=32`` with weight ``-1`` on actions
    ``1, 2, 3, 4, 6`` and zero on ``features[8]`` (unchanged native scent).
    """
    w = [0] * (7 * 16)
    for action in range(7):
        if action not in (REST, GATHER):
            w[16 * action + 0] = -1
    return w


# ---------------------------------------------------------------------------
# Exact native W32 mem::Net expression, recurrence, features, and 7-action rule
# ---------------------------------------------------------------------------

def express_native_net(
    strand_a: list[int],
    strand_b: list[int],
    size_a: int,
    size_b: int,
    *,
    self_connections: bool,
) -> dict[str, Any]:
    """Express diploid W32 ``mem::Net`` matching ``sixrow_engine.hpp`` verbatim."""
    require(type(self_connections) is bool, "self_connections must be bool")
    integer(size_a, 0, MAX_ROWS)
    integer(size_b, 0, MAX_ROWS)
    need_a = OFFSETS[size_a]
    need_b = OFFSETS[size_b]
    require(len(strand_a) >= need_a, f"strand_a length {len(strand_a)} < OFFSETS[{size_a}]={need_a}")
    require(len(strand_b) >= need_b, f"strand_b length {len(strand_b)} < OFFSETS[{size_b}]={need_b}")
    sa = [integer(int(x), -3, 3) if type(x) is int else integer(x, -3, 3) for x in strand_a[:need_a]]
    sb = [integer(int(x), -3, 3) if type(x) is int else integer(x, -3, 3) for x in strand_b[:need_b]]
    rows = max(size_a, size_b)
    width = OFFSETS[rows]
    summed = [(sa[k] if k < need_a else 0) + (sb[k] if k < need_b else 0) for k in range(width)]
    sense: list[int] = []
    diag: list[int] = []
    edges: list[list[int]] = []
    out: list[list[int]] = []
    for i in range(rows):
        base = OFFSETS[i]
        sense.append(_sign(summed[base]))
        diag.append(_sign(summed[sixrow_contract.link_index(i, i)]) if self_connections else 0)
        edges.append([_sign(summed[sixrow_contract.link_index(i, j)]) for j in range(i)])
        out.append([summed[base + 2 + a] for a in range(7)])
    return {
        "rows": rows,
        "strand_a": sa,
        "strand_b": sb,
        "strand_a_size": size_a,
        "strand_b_size": size_b,
        "summed_genes": summed,
        "sense": sense,
        "diag": diag,
        "edges": edges,
        "out": out,
        "self_connections": self_connections,
        "has_nonzero_diag": any(d != 0 for d in diag),
        "has_sensory": any(s != 0 for s in sense),
        "has_motor_contrast": any(len(set(row_o)) > 1 for row_o in out),
    }


def apply_native_net(net: dict[str, Any], h: list[int], x: int) -> list[int]:
    """Exact replica of ``duet::apply_net`` (descending order, ``j <= i`` if enabled)."""
    rows = net["rows"]
    if rows == 0:
        return []
    sense = net["sense"]
    diag = net["diag"]
    edges = net["edges"]
    use_self = net["self_connections"]
    after = [0] * rows
    for i in range(rows - 1, -1, -1):
        v = sense[i] * x
        if use_self:
            v += h[i] * diag[i]
        row_e = edges[i]
        for j in range(i):
            v += h[j] * row_e[j]
        after[i] = _clip_state(v)
    return after


def native_scores(net: dict[str, Any], h: list[int], gain: int = GAIN) -> list[int]:
    """Exact replica of ``mem::Net::scores`` (``gain=96``)."""
    offsets = [0] * 7
    rows = net["rows"]
    out = net["out"]
    for i in range(rows):
        v = _sign(h[i]) * gain
        if v == 0:
            continue
        row_o = out[i]
        for a in range(7):
            offsets[a] += v * row_o[a]
    return offsets


def native_w32_features(
    *,
    energy: int,
    health: int = 80,
    resource: int = 64,
    scent: int = 0,
    waste: int = 0,
    age: int = 0,
    uid: int = 1,
    tick: int = 0,
    north_empty: bool = True,
    east_empty: bool = True,
    wdl: int = 0,
    jungle: int = 0,
    impact: int = 0,
    pending: int = 0,
    terrain: int = 0,
) -> list[int]:
    """Exact 16-entry W32 native feature vector (``full_evolution_v2.cu``).

    Strictly preserves native ``features[8] = clamp_i8(scent / 4 - 16)`` with
    ZERO external ``cue`` override.
    """
    return [
        32,
        _clamp_i8(_c_div(energy, 8) - 16),
        _clamp_i8(_c_div(health, 4) - 16),
        _clamp_i8(_c_div(resource, 4) - 16),
        _clamp_i8(wdl * 8 - 16),
        _clamp_i8(jungle - 16),
        _clamp_i8(_c_div(impact, 4) - 16),
        _clamp_i8(_c_div(pending, 4) - 16),
        _clamp_i8(_c_div(scent, 4) - 16),
        _clamp_i8(_c_div(waste, 4) - 16),
        _clamp_i8(_c_div(age, 8) - 16),
        16 if north_empty else -16,
        16 if east_empty else -16,
        16 if (uid & 1) else -16,
        16 if (tick & 1) else -16,
        _clamp_i8(resource - impact - terrain * 8),
    ]


def decide_native_action(
    policy_weights: list[int],
    features: list[int],
    offsets: list[int],
) -> tuple[list[int], int]:
    """Compute exact 7-action W32 logits and lowest-index winning action."""
    require(len(policy_weights) == 112, "native_policy_weights must have length 112")
    require(len(features) == 16, "features must have length 16")
    require(len(offsets) == 7, "offsets must have length 7")
    logits = [
        sum(features[f] * policy_weights[16 * a + f] for f in range(16)) + offsets[a]
        for a in range(7)
    ]
    return logits, logits.index(max(logits))


# ---------------------------------------------------------------------------
# Native-representable <=6-row diagnostic baselines (strictly outside evolution)
# ---------------------------------------------------------------------------

def _make_baseline_spec(
    name: str,
    rows: int,
    edits: tuple[tuple[int, int], ...],
    *,
    self_connections_required: bool,
    description: str,
    known_artifact_notes: list[str],
) -> dict[str, Any]:
    integer(rows, 1, MAX_ROWS)
    strand_a = [0] * OFFSETS[rows]
    strand_b = [0] * OFFSETS[rows]
    for idx, val in edits:
        integer(idx, 0, OFFSETS[rows] - 1)
        integer(val, -3, 3)
        strand_a[idx] = val
    control = {
        "name": name,
        "rows": rows,
        "strand_a": strand_a,
        "strand_a_size": rows,
        "strand_b": strand_b,
        "strand_b_size": rows,
        "input_mode": "native_energy",
        "self_connections_required": self_connections_required,
        "externally_supplied_computation": False,
        "native_sensors_unchanged": True,
        "uses_external_cue_product": False,
        "uses_native_controller_action": True,
        "uses_external_tables": False,
    }
    val_true = sixrow_contract.validate_positive_control(
        control, self_connections=True, input_mode="native_energy", max_rows=MAX_ROWS
    )
    try:
        sixrow_contract.validate_positive_control(
            control, self_connections=False, input_mode="native_energy", max_rows=MAX_ROWS
        )
        valid_false = True
    except ValueError:
        valid_false = False
    require(valid_false == (not self_connections_required),
            f"{name} representability mismatch under self_connections=False")
    net = express_native_net(
        strand_a, strand_b, rows, rows, self_connections=self_connections_required
    )
    return {
        "label": name,
        "classification": CLASSIFICATION_DIAGNOSTIC,
        "inside_evolving_population": False,
        "evolved_through_selection": False,
        "execution_authority": False,
        "input_mode": "native_energy",
        "externally_supplied_computation": False,
        "native_sensors_unchanged": True,
        "zero_external_tables": True,
        "zero_hidden_layers": True,
        "self_connections_required": self_connections_required,
        "representable_under_self_connections_false": valid_false,
        "representable_under_self_connections_true": bool(val_true["representable"]),
        "contract_validation": val_true,
        "rows": rows,
        "max_rows": MAX_ROWS,
        "diag": list(net["diag"]),
        "nonzero_alleles": sum(1 for v in strand_a if v != 0) + sum(1 for v in strand_b if v != 0),
        "description": description,
        "known_artifact_notes": known_artifact_notes,
        "control": control,
        "net": net,
        "policy_weights": _neutral_native_policy_weights(),
        "strands_sha256": digest([strand_a, strand_b]),
    }


def build_diagnostic_baselines() -> dict[str, dict[str, Any]]:
    """Construct and contract-validate the four native-energy <=6-row diagnostic baselines."""
    link = sixrow_contract.link_index
    diff_edits = (
        (OFFSETS[0], 1),
        (OFFSETS[1], 1),
        (link(1, 0), -1),
        (OFFSETS[1] + 2 + REST, -1),
        (OFFSETS[1] + 2 + GATHER, 1),
    )
    acc_edits = (
        (OFFSETS[0], 1),
        (link(0, 0), 1),
        (OFFSETS[0] + 2 + REST, -1),
        (OFFSETS[0] + 2 + GATHER, 1),
    )
    alt_edits = (
        (OFFSETS[0], 1),
        (link(0, 0), -1),
        (OFFSETS[0] + 2 + REST, -1),
        (OFFSETS[0] + 2 + GATHER, 1),
    )
    # 6-row CIC (cascaded integrator-comb) sliding 3-tick energy-delta hysteresis:
    #   r0_t = E_t
    #   r1_t = E_t - E_{t-1} = dE_t       (exact 1-tick energy delta; r1_0 = E_0)
    #   r2_t = r1_{t-1} = dE_{t-1}
    #   r3_t = r2_{t-1} = dE_{t-2}
    #   r4_t = r3_{t-1} = dE_{t-3}        (r4_3 = E_0)
    #   r5_t = clip(r5_{t-1} + r1_{t-1} - r4_{t-1})  (diag[5]=+1)
    # For t >= 4 (assuming no startup clipping), +E_0 and -E_0 cancel exactly, so
    #   r5_t = dE_{t-1} + dE_{t-2} + dE_{t-3} = E_{t-1} - E_{t-4}.
    # Readout: motor(5, GATHER)=+1, motor(5, REST)=-1.
    hyst_edits = (
        (OFFSETS[0], 1),
        (OFFSETS[1], 1), (link(1, 0), -1),
        (link(2, 1), 1),
        (link(3, 2), 1),
        (link(4, 3), 1),
        (link(5, 5), 1), (link(5, 1), 1), (link(5, 4), -1),
        (OFFSETS[5] + 2 + REST, -1),
        (OFFSETS[5] + 2 + GATHER, 1),
    )
    return {
        "native_2row_energy_diff": _make_baseline_spec(
            "native_2row_energy_diff",
            2,
            diff_edits,
            self_connections_required=False,
            description=(
                "2-row strict j<i comparator: r0=E_t, r1=E_t-E_{t-1}=dE_t; "
                "zero DC energy bias, reacts in 1 tick, zero glitch resistance."
            ),
            known_artifact_notes=[
                "Zero hysteresis: a single spoiled/unspoiled glitch flips output immediately.",
                "Memory vanishes after 1 Rest tick (dE=0 => r1=0).",
            ],
        ),
        "native_1row_diag_accumulator": _make_baseline_spec(
            "native_1row_diag_accumulator",
            1,
            acc_edits,
            self_connections_required=True,
            description=(
                "1-row j<=i self-loop accumulator: h0=clip(h0+E_t) with diag=+1; "
                "saturates positively at +1023 on strictly positive living energy E_t > 0."
            ),
            known_artifact_notes=[
                "Because living energy E_t > 0 always, h0 ramps monotonically to +1023 "
                "regardless of spoiled harvests (constant-positive DC saturation artifact, NOT confidence).",
            ],
        ),
        "native_1row_diag_alternator": _make_baseline_spec(
            "native_1row_diag_alternator",
            1,
            alt_edits,
            self_connections_required=True,
            description=(
                "1-row j<=i alternating self-loop: h0=clip(E_t-h0) with diag=-1; "
                "computes alternating energy sum with strong even/odd tick-parity sensitivity."
            ),
            known_artifact_notes=[
                "Alternating sign induces an even/odd tick-parity artifact on spoiled patches: "
                "even ticks retain +E_0 and falsely predict Gather while odd ticks turn negative.",
            ],
        ),
        "native_multi_row_hysteresis": _make_baseline_spec(
            "native_multi_row_hysteresis",
            6,
            hyst_edits,
            self_connections_required=True,
            description=(
                "6-row j<=i CIC sliding 3-tick energy-delta hysteresis (diag=[0,0,0,0,0,+1]): "
                "exact startup E_0 cancellation at t=4 gives r5=dE_{t-1}+dE_{t-2}+dE_{t-3} "
                "with zero DC bias and zero saturation on bounded harvests."
            ),
            known_artifact_notes=[
                "Startup transient for t=0..3 carries +E_0 before exact cancellation at t=4 "
                "(requires peak |r5| < 1023 during t=1..3).",
                "In closed-loop foraging, resting emits dE=0 so r5 decays to 0 after 3 Rest ticks "
                "and loses the memory of why gathering stopped (no cue-conditioned state).",
                "Linear sum resists equal-magnitude single contradictions (2*good+1*bad keeps sign), "
                "not arbitrarily large shock magnitudes.",
            ],
        ),
    }


def _subject_summary_meta(subject: dict[str, Any]) -> dict[str, Any]:
    return {
        "label": subject["label"],
        "classification": subject["classification"],
        "inside_evolving_population": subject["inside_evolving_population"],
        "evolved_through_selection": subject["evolved_through_selection"],
        "rows": subject["rows"],
        "diag": subject["diag"],
        "has_nonzero_diag": subject["net"]["has_nonzero_diag"],
        "self_connections": subject["net"]["self_connections"],
        "input_mode": "native_energy",
        "externally_supplied_computation": False,
        "native_sensors_unchanged": True,
        "arm": subject.get("arm"),
        "origin": subject.get("origin"),
        "origin_stratum": subject.get("origin_stratum"),
        "uid": subject.get("uid"),
        "generation_depth": subject.get("generation_depth"),
        "strands_sha256": subject["strands_sha256"],
    }


# ---------------------------------------------------------------------------
# Held-out panel generators (strictly native end-of-tick energy trajectories)
# ---------------------------------------------------------------------------

def _safe_e0(rng: Random, net_deltas: list[int]) -> int:
    """Choose positive living E_0 so energy stays in [32, 920] across entire panel."""
    running = 0
    min_run = 0
    max_run = 0
    for d in net_deltas:
        running += d
        if running < min_run:
            min_run = running
        if running > max_run:
            max_run = running
    lo = max(64, 32 - min_run)
    hi = min(820, 920 - max_run)
    require(lo <= hi, f"cannot pick safe E_0 for delta excursion [{min_run}, {max_run}]")
    # Sample inside a realistic band near the lower safe edge for positive panels
    # and slightly above lo for declining panels (avoiding artificial saturation).
    span = min(100, hi - lo)
    return rng.randint(lo, lo + span)


def _generate_panels(regime: str, panels: int, base_seed: int) -> list[dict[str, Any]]:
    require(regime in REGIMES, f"unsupported regime {regime!r}")
    integer(panels, 1, 5000)
    rng = Random(base_seed + 100_003 * (REGIMES.index(regime) + 1))
    out: list[dict[str, Any]] = []
    for idx in range(panels):
        # Strictly balanced polarities so constant actions cap at 50%.
        init_pol = 1 if (idx % 2 == 0) else -1
        uptake = rng.randint(7, 10)
        good_delta = uptake - 1       # native W32: +uptake - 1 upkeep
        bad_delta = -uptake - 1       # native W32: -uptake - 1 upkeep
        if regime == "repeated_consistent":
            t_len = 48
            pols = [init_pol] * t_len
            deltas = [good_delta if init_pol > 0 else bad_delta] * t_len
            e0 = _safe_e0(rng, deltas)
            out.append({
                "panel": idx,
                "init_pol": init_pol,
                "uptake": uptake,
                "e0": e0,
                "polarities": pols,
                "deltas": deltas,
                "glitch_tick": None,
                "switch_tick": None,
            })
        elif regime == "single_contradiction":
            t_len = 48
            glitch_tick = rng.randint(12, 30)
            pols = [init_pol] * t_len
            deltas = [good_delta if init_pol > 0 else bad_delta] * t_len
            # Single misleading spoiled/unspoiled harvest glitch at glitch_tick.
            deltas[glitch_tick] = bad_delta if init_pol > 0 else good_delta
            e0 = _safe_e0(rng, deltas)
            out.append({
                "panel": idx,
                "init_pol": init_pol,
                "uptake": uptake,
                "e0": e0,
                "polarities": pols,
                "deltas": deltas,
                "glitch_tick": glitch_tick,
                "switch_tick": None,
            })
        elif regime == "sustained_contradiction":
            t_len = 64
            switch_tick = rng.randint(16, 28)
            pols = [init_pol if t < switch_tick else -init_pol for t in range(t_len)]
            deltas = [good_delta if p > 0 else bad_delta for p in pols]
            e0 = _safe_e0(rng, deltas)
            out.append({
                "panel": idx,
                "init_pol": init_pol,
                "uptake": uptake,
                "e0": e0,
                "polarities": pols,
                "deltas": deltas,
                "glitch_tick": None,
                "switch_tick": switch_tick,
            })
        else:  # costly_foraging (closed-loop native W32 physics)
            t_len = 64
            glitch_tick = rng.randint(8, 15)
            switch_tick = rng.randint(18, 34)
            pols = [init_pol if t < switch_tick else -init_pol for t in range(t_len)]
            spoiled_seq = [(p < 0) ^ (t == glitch_tick) for t, p in enumerate(pols)]
            e0 = rng.randint(96, 128)
            out.append({
                "panel": idx,
                "init_pol": init_pol,
                "uptake": uptake,
                "movement_cost": 1,
                "e0": e0,
                "polarities": pols,
                "spoiled_seq": spoiled_seq,
                "glitch_tick": glitch_tick,
                "switch_tick": switch_tick,
            })
    return out


# ---------------------------------------------------------------------------
# Dual-layer subject evaluation (native_7action & pure controller_offset)
# ---------------------------------------------------------------------------

def _pred_from_action(action: int) -> int:
    return 1 if action == GATHER else -1


def _pred_from_offsets(offsets: list[int]) -> int:
    diff = offsets[GATHER] - offsets[REST]
    if diff > 0:
        return 1
    if diff < 0:
        return -1
    return 0


def _cp_bounds(successes: int, assigned: int) -> dict[str, Any]:
    return yield_bounds.interval(successes, assigned)


def _eval_open_loop_regime(
    subject: dict[str, Any],
    regime: str,
    panels: list[dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate subject on controlled native-energy trajectories (regimes a, b, c)."""
    net = subject["net"]
    pol_w = subject["policy_weights"]
    rows = net["rows"]
    uid = int(subject.get("uid") or 1)
    n_panels = len(panels)

    # Track both layers: native_7action and pure controller_offset.
    stats: dict[str, dict[str, Any]] = {}
    for layer in ("native_7action", "controller_offset"):
        stats[layer] = {
            "panel_accs": [],
            "good_accs": [],
            "bad_accs": [],
            "preds_seen": set(),
            "panels_ge_80": 0,
            "est_total": 0,
            "est_resisted": 0,
            "uncond_resisted": 0,
            "good_glitch_est": 0,
            "good_glitch_resisted": 0,
            "bad_glitch_est": 0,
            "bad_glitch_resisted": 0,
            "pre_sw_ok": 0,
            "rev_sens": 0,
            "rev_hold_ok": 0,
            "rev_latencies": [],
            "post_sw_accs": [],
            "pos_to_neg_rev": 0,
            "pos_to_neg_tot": 0,
            "neg_to_pos_rev": 0,
            "neg_to_pos_tot": 0,
            "abstain_ticks": 0,
            "total_eval_ticks": 0,
        }

    for p in panels:
        energy = p["e0"]
        h = [0] * rows
        t_len = len(p["deltas"])
        pols = p["polarities"]
        deltas = p["deltas"]
        g_tick = p["glitch_tick"]
        sw_tick = p["switch_tick"]
        warmup = 6  # past CIC startup cancellation at t=4

        layer_preds: dict[str, list[int]] = {"native_7action": [], "controller_offset": []}
        for t in range(t_len):
            feats = native_w32_features(
                energy=energy,
                health=80,
                resource=64,
                scent=2 * t,
                waste=t,
                age=t,
                uid=uid,
                tick=t,
            )
            offsets = native_scores(net, h, gain=GAIN)
            _, action = decide_native_action(pol_w, feats, offsets)
            p_act = _pred_from_action(action)
            p_off = _pred_from_offsets(offsets)
            layer_preds["native_7action"].append(p_act)
            layer_preds["controller_offset"].append(p_off)
            stats["native_7action"]["preds_seen"].add(p_act)
            stats["controller_offset"]["preds_seen"].add(p_off)

            # Native end-of-tick energy transition and duet::remember(net, h, energy).
            energy += deltas[t]
            h = apply_native_net(net, h, energy)

        for layer in ("native_7action", "controller_offset"):
            st = stats[layer]
            preds = layer_preds[layer]
            eval_slice = range(warmup, t_len)
            correct = sum(1 for t in eval_slice if preds[t] == pols[t])
            abst = sum(1 for t in eval_slice if preds[t] == 0)
            n_eval = t_len - warmup
            acc = correct / n_eval
            st["panel_accs"].append(acc)
            st["abstain_ticks"] += abst
            st["total_eval_ticks"] += n_eval
            if p["init_pol"] > 0:
                st["good_accs"].append(acc)
            else:
                st["bad_accs"].append(acc)
            if acc >= 0.80:
                st["panels_ge_80"] += 1

            if regime == "single_contradiction":
                assert g_tick is not None
                base_pol = p["init_pol"]
                win = range(g_tick + 1, min(t_len, g_tick + 1 + RESIST_WINDOW_AFTER_GLITCH))
                resisted = all(preds[t] == base_pol for t in win)
                if resisted:
                    st["uncond_resisted"] += 1
                if preds[g_tick] == base_pol:
                    st["est_total"] += 1
                    if resisted:
                        st["est_resisted"] += 1
                    if base_pol > 0:
                        st["good_glitch_est"] += 1
                        if resisted:
                            st["good_glitch_resisted"] += 1
                    else:
                        st["bad_glitch_est"] += 1
                        if resisted:
                            st["bad_glitch_resisted"] += 1

            elif regime == "sustained_contradiction":
                assert sw_tick is not None
                old_pol = p["init_pol"]
                new_pol = -old_pol
                pre_ok = preds[sw_tick] == old_pol
                if pre_ok:
                    st["pre_sw_ok"] += 1
                post_win = range(sw_tick + 5, t_len)
                st["post_sw_accs"].append(sum(1 for t in post_win if preds[t] == new_pol) / len(post_win))
                if old_pol > 0:
                    st["pos_to_neg_tot"] += 1
                else:
                    st["neg_to_pos_tot"] += 1
                first_flip = None
                for t in range(sw_tick + 1, min(t_len, sw_tick + 1 + REVERSAL_WINDOW_AFTER_SWITCH)):
                    if preds[t] == new_pol:
                        first_flip = t
                        break
                sustained = (
                    first_flip is not None
                    and first_flip + REVERSAL_HOLD_TICKS <= t_len
                    and all(preds[t] == new_pol for t in range(first_flip, first_flip + REVERSAL_HOLD_TICKS))
                )
                if pre_ok and first_flip is not None:
                    st["rev_sens"] += 1
                    st["rev_latencies"].append(float(first_flip - sw_tick))
                if pre_ok and sustained:
                    st["rev_hold_ok"] += 1
                    if old_pol > 0:
                        st["pos_to_neg_rev"] += 1
                    else:
                        st["neg_to_pos_rev"] += 1

    out: dict[str, Any] = {}
    for layer in ("native_7action", "controller_offset"):
        st = stats[layer]
        mean_acc = _mean(st["panel_accs"])
        good_acc = _mean(st["good_accs"])
        bad_acc = _mean(st["bad_accs"])
        trivial_constant = (len(st["preds_seen"]) <= 1) or (good_acc >= 0.99 and bad_acc <= 0.01) or (bad_acc >= 0.99 and good_acc <= 0.01)
        entry: dict[str, Any] = {
            "panels": n_panels,
            "mean_accuracy": mean_acc,
            "std_accuracy": _std(st["panel_accs"]),
            "good_patch_accuracy": good_acc,
            "spoiled_patch_accuracy": bad_acc,
            "abstention_rate": st["abstain_ticks"] / st["total_eval_ticks"] if st["total_eval_ticks"] else 0.0,
            "panels_ge_80": st["panels_ge_80"],
            "panels_ge_80_cp95": _cp_bounds(st["panels_ge_80"], n_panels),
            "distinct_predictions": sorted(st["preds_seen"]),
            "trivial_constant_artifact": trivial_constant,
        }
        if regime == "single_contradiction":
            entry.update({
                "unconditional_glitch_resistance_count": st["uncond_resisted"],
                "unconditional_glitch_resistance_cp95": _cp_bounds(st["uncond_resisted"], n_panels),
                "established_glitch_denominator": st["est_total"],
                "established_glitch_resisted": st["est_resisted"],
                "established_glitch_resistance_rate": (st["est_resisted"] / st["est_total"]) if st["est_total"] else 0.0,
                "established_glitch_resistance_cp95": _cp_bounds(st["est_resisted"], st["est_total"]) if st["est_total"] else None,
                "good_patch_glitch_resisted": st["good_glitch_resisted"],
                "good_patch_glitch_denominator": st["good_glitch_est"],
                "spoiled_patch_glitch_resisted": st["bad_glitch_resisted"],
                "spoiled_patch_glitch_denominator": st["bad_glitch_est"],
                "bidirectional_glitch_resistance": bool(
                    st["good_glitch_est"] > 0 and st["bad_glitch_est"] > 0
                    and st["good_glitch_resisted"] > 0 and st["bad_glitch_resisted"] > 0
                    and not trivial_constant
                ),
            })
        elif regime == "sustained_contradiction":
            entry.update({
                "pre_switch_correct_count": st["pre_sw_ok"],
                "pre_switch_correct_cp95": _cp_bounds(st["pre_sw_ok"], n_panels),
                "reversal_sensitive_count": st["rev_sens"],
                "reversal_sensitivity_cp95": _cp_bounds(st["rev_sens"], n_panels),
                "sustained_reversal_count": st["rev_hold_ok"],
                "sustained_reversal_cp95": _cp_bounds(st["rev_hold_ok"], n_panels),
                "pos_to_neg_sustained": st["pos_to_neg_rev"],
                "pos_to_neg_total": st["pos_to_neg_tot"],
                "neg_to_pos_sustained": st["neg_to_pos_rev"],
                "neg_to_pos_total": st["neg_to_pos_tot"],
                "mean_reversal_latency_ticks": _mean(st["rev_latencies"]) if st["rev_latencies"] else None,
                "median_reversal_latency_ticks": _median(st["rev_latencies"]),
                "max_reversal_latency_ticks": max(st["rev_latencies"]) if st["rev_latencies"] else None,
                "mean_post_switch_accuracy": _mean(st["post_sw_accs"]),
                "bidirectional_reversal": bool(st["pos_to_neg_rev"] > 0 and st["neg_to_pos_rev"] > 0),
            })
        out[layer] = entry
    return out


def _eval_costly_foraging(subject: dict[str, Any], panels: list[dict[str, Any]]) -> dict[str, Any]:
    """Closed-loop physical foraging under native W32 move/gather/rest energy costs."""
    net = subject["net"]
    pol_w = subject["policy_weights"]
    rows = net["rows"]
    uid = int(subject.get("uid") or 1)
    n_panels = len(panels)

    net_energies: list[float] = []
    good_init_energies: list[float] = []
    spoiled_init_energies: list[float] = []
    alive_count = 0
    profitable_count = 0
    survival_ticks_list: list[float] = []
    totals = Counter()

    for p in panels:
        n_sites = 8
        site = 0
        stocks = [96] * n_sites
        scents = [0] * n_sites
        wastes = [0] * n_sites
        energy = p["e0"]
        health = 80
        age = 0
        alive = True
        h = [0] * rows
        move_cost = p["movement_cost"]
        uptake_cap = p["uptake"]
        t_len = len(p["spoiled_seq"])
        ticks_survived = 0

        for t in range(t_len):
            if not alive:
                break
            feats = native_w32_features(
                energy=energy,
                health=health,
                resource=stocks[site],
                scent=scents[site],
                waste=wastes[site],
                age=age,
                uid=uid,
                tick=t,
            )
            offsets = native_scores(net, h, gain=GAIN)
            _, action = decide_native_action(pol_w, feats, offsets)

            # Native W32 apply_agent_effects (full_evolution_v2.cu).
            energy -= 1  # base metabolic upkeep
            scents[site] = min(4095, scents[site] + 2)
            wastes[site] = min(4095, wastes[site] + 1)
            if action in MOVE_ACTIONS:
                totals["moves"] += 1
                energy -= move_cost
                delta_site = -1 if action in (1, 4) else 1
                site = (site + delta_site) % n_sites
            elif action == REST:
                totals["rests"] += 1
                energy += 1
            elif action == GATHER:
                totals["gathers"] += 1
                if stocks[site] > 0:
                    take = min(stocks[site], uptake_cap)
                    stocks[site] -= take
                    wastes[site] = min(4095, wastes[site] + take)
                    if p["spoiled_seq"][t]:
                        totals["bad_gathers"] += 1
                        energy -= take
                    else:
                        totals["good_gathers"] += 1
                        energy += take
                else:
                    totals["empty_gathers"] += 1
            else:
                totals["others"] += 1

            # Gentle site regeneration across ring corridor (<= carrying cap 96).
            for s_idx in range(n_sites):
                if stocks[s_idx] < 96:
                    stocks[s_idx] = min(96, stocks[s_idx] + 2)

            age += 1
            ticks_survived += 1
            if energy <= 0:
                alive = False
                energy = max(-32768, energy)
                break
            # Native end-of-tick duet::remember(energy).
            h = apply_native_net(net, h, energy)

        net_e = float(energy - p["e0"])
        net_energies.append(net_e)
        if p["init_pol"] > 0:
            good_init_energies.append(net_e)
        else:
            spoiled_init_energies.append(net_e)
        if alive:
            alive_count += 1
        if net_e > 0.0:
            profitable_count += 1
        survival_ticks_list.append(float(ticks_survived))

    non_empty_gathers = totals["good_gathers"] + totals["bad_gathers"]
    return {
        "panels": n_panels,
        "mean_net_energy": _mean(net_energies),
        "std_net_energy": _std(net_energies),
        "median_net_energy": _median(net_energies),
        "mean_net_energy_vs_rest": _mean(net_energies),  # REST achieves net_energy == 0 exactly
        "good_init_mean_net_energy": _mean(good_init_energies),
        "spoiled_init_mean_net_energy": _mean(spoiled_init_energies),
        "alive_count": alive_count,
        "alive_cp95": _cp_bounds(alive_count, n_panels),
        "profitable_count": profitable_count,
        "profitable_cp95": _cp_bounds(profitable_count, n_panels),
        "mean_survival_ticks": _mean(survival_ticks_list),
        "gathers": totals["gathers"],
        "good_gathers": totals["good_gathers"],
        "bad_gathers": totals["bad_gathers"],
        "empty_gathers": totals["empty_gathers"],
        "moves": totals["moves"],
        "rests": totals["rests"],
        "others": totals["others"],
        "good_gather_fraction": (totals["good_gathers"] / non_empty_gathers) if non_empty_gathers else None,
        "externally_supplied_computation": False,
        "native_sensors_unchanged": True,
    }


def evaluate_subject(subject: dict[str, Any], panel_sets: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Evaluate a single diagnostic or evolved subject across all 4 native regimes."""
    regimes_out = {
        "repeated_consistent": _eval_open_loop_regime(subject, "repeated_consistent", panel_sets["repeated_consistent"]),
        "single_contradiction": _eval_open_loop_regime(subject, "single_contradiction", panel_sets["single_contradiction"]),
        "sustained_contradiction": _eval_open_loop_regime(subject, "sustained_contradiction", panel_sets["sustained_contradiction"]),
        "costly_foraging": _eval_costly_foraging(subject, panel_sets["costly_foraging"]),
    }
    rc = regimes_out["repeated_consistent"]["native_7action"]
    sc = regimes_out["single_contradiction"]["native_7action"]
    su = regimes_out["sustained_contradiction"]["native_7action"]
    cf = regimes_out["costly_foraging"]
    qualifies_native_confidence = bool(
        not rc["trivial_constant_artifact"]
        and rc["mean_accuracy"] >= 0.70
        and sc["bidirectional_glitch_resistance"]
        and sc["established_glitch_resistance_rate"] >= 0.50
        and su["bidirectional_reversal"]
        and su["mean_post_switch_accuracy"] >= 0.65
        and cf["mean_net_energy"] > 0.0
    )
    return {
        "meta": _subject_summary_meta(subject),
        "regimes": regimes_out,
        "meets_native_confidence_criteria": qualifies_native_confidence,
    }


# ---------------------------------------------------------------------------
# Evolved descendant handoff loader (supports campaign & fixture payloads)
# ---------------------------------------------------------------------------

def _normalize_evolved_agent(
    raw_entry: dict[str, Any],
    *,
    default_self_connections: bool | None = None,
    default_arm: str | None = None,
    default_origin: int | None = None,
    default_stratum: str = "unknown",
) -> dict[str, Any]:
    """Convert an exported ``runner.export_descendants`` record into a subject."""
    agent = raw_entry.get("agent", raw_entry)
    sw = agent["sixrow_weights"]
    use_self = bool(sw.get("self_connections", default_self_connections))
    size_a = int(sw["strand_a_size"])
    size_b = int(sw["strand_b_size"])
    rows = int(sw["rows"])
    require(0 <= rows <= MAX_ROWS, f"evolved agent exceeded {MAX_ROWS} rows: {rows}")
    require(max(size_a, size_b) == rows, f"row count mismatch: rows={rows}, sizes=({size_a},{size_b})")
    net = express_native_net(
        list(sw["strand_a"]),
        list(sw["strand_b"]),
        size_a,
        size_b,
        self_connections=use_self,
    )
    # Fail closed if exported diag disagrees with expressed genotype.
    if "diag" in sw:
        exp_diag = [int(v) for v in sw["diag"]][:rows]
        require(exp_diag == net["diag"], f"exported diag {exp_diag} != expressed diag {net['diag']}")
    policy_weights = [int(v) for v in agent["native_policy_weights"]]
    require(len(policy_weights) == 112, "evolved native_policy_weights must have length 112")
    arm = str(raw_entry.get("arm", default_arm or "unknown"))
    origin = raw_entry.get("origin", default_origin)
    stratum = str(raw_entry.get("origin_stratum", raw_entry.get("stratum", default_stratum)))
    uid = int(agent.get("uid", 0))
    label = raw_entry.get(
        "label",
        f"evolved_sc{int(use_self)}_{arm}_{stratum}_o{origin}_u{uid}",
    )
    return {
        "label": label,
        "classification": CLASSIFICATION_EVOLVED,
        "inside_evolving_population": True,
        "evolved_through_selection": True,
        "execution_authority": False,
        "input_mode": "native_energy",
        "externally_supplied_computation": False,
        "native_sensors_unchanged": True,
        "arm": arm,
        "origin": origin,
        "origin_stratum": stratum,
        "uid": uid,
        "generation_depth": int(agent.get("generation_depth", 0)),
        "rows": rows,
        "diag": list(net["diag"]),
        "net": net,
        "policy_weights": policy_weights,
        "strands_sha256": digest([net["strand_a"], net["strand_b"]]),
    }


def _collect_group_entries(group_obj: Any, use_self: bool) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Extract live evolved descendants and origin-stratum counts from a handoff group."""
    subjects: list[dict[str, Any]] = []
    origin_counts: dict[str, Any] = {
        "surviving_origins": 0,
        "random_protected_origins": 0,
        "extinct_origins": 0,
        "extinct_no_living_descendant": 0,
        "total_agents_loaded": 0,
    }
    if isinstance(group_obj, list):
        for item in group_obj:
            subjects.append(_normalize_evolved_agent(item, default_self_connections=use_self))
            origin_counts["total_agents_loaded"] += 1
        return subjects, origin_counts
    require(isinstance(group_obj, dict), f"unexpected handoff group type {type(group_obj).__name__}")
    # Preserve explicit extinct/surviving/protected accounting if present.
    if "origin_counts" in group_obj and isinstance(group_obj["origin_counts"], dict):
        for k, v in group_obj["origin_counts"].items():
            origin_counts[k] = v
    strata_map = group_obj.get("strata") or group_obj.get("origin_strata")
    if isinstance(strata_map, dict):
        for stratum_name, entries in strata_map.items():
            if not isinstance(entries, list):
                continue
            if "extinct" in stratum_name:
                origin_counts["extinct_origins"] += len(entries) if not entries else sum(
                    1 for e in entries if e.get("alive", True) is False or not e.get("agent", e).get("sixrow_weights")
                )
            for item in entries:
                agent = item.get("agent", item) if isinstance(item, dict) else None
                if not isinstance(agent, dict) or "sixrow_weights" not in agent:
                    origin_counts["extinct_no_living_descendant"] += 1
                    continue
                subjects.append(
                    _normalize_evolved_agent(item, default_self_connections=use_self, default_stratum=stratum_name)
                )
                origin_counts["total_agents_loaded"] += 1
    for key in ("descendants", "agents", "samples", "sampled_descendants"):
        entries = group_obj.get(key)
        if isinstance(entries, list):
            for item in entries:
                agent = item.get("agent", item) if isinstance(item, dict) else None
                if not isinstance(agent, dict) or "sixrow_weights" not in agent:
                    origin_counts["extinct_no_living_descendant"] += 1
                    continue
                subjects.append(_normalize_evolved_agent(item, default_self_connections=use_self))
                origin_counts["total_agents_loaded"] += 1
    return subjects, origin_counts


def _convert_flat_handoff_entry(raw: dict[str, Any]) -> dict[str, Any]:
    """Wrap a flat ``eiel.sixrow_1024_handoff.v1`` descendant into the nested format."""
    if "agent" in raw and isinstance(raw["agent"], dict) and "sixrow_weights" in raw["agent"]:
        return raw
    ancestry = raw.get("ancestry") or {}
    return {
        "arm": str(raw.get("arm", "active")),
        "origin": raw.get("origin"),
        "origin_stratum": str(raw.get("origin_stratum", "unknown")),
        "sample_stratum": str(raw.get("sample_stratum", "unknown")),
        "sample_tick": int(raw.get("sample_tick", 0)),
        "protected": bool(raw.get("protected", False)),
        "extinct": bool(raw.get("extinct", False)),
        "alive_at_sample": bool(raw.get("alive_at_sample", True)),
        "origin_cohort": str(raw.get("origin_cohort", "main_4096")),
        "label": (
            f"evolved_sc{int(bool(raw['self_connections']))}_{raw.get('origin_cohort', 'main')}_"
            f"{raw.get('origin_stratum', 'unk')}_p{int(bool(raw.get('protected', False)))}_"
            f"o{raw.get('origin')}_t{raw.get('sample_tick', 0)}_u{raw.get('uid', 0)}"
        ),
        "agent": {
            "uid": int(raw.get("uid", 0)),
            "generation_depth": int(ancestry.get("generation_depth", raw.get("generation_depth", 0))),
            "native_policy_weights": raw["native_policy_weights"],
            "sixrow_weights": {
                "rows": int(raw["rows"]),
                "strand_a": raw["strand_a"],
                "strand_b": raw["strand_b"],
                "strand_a_size": int(raw["strand_a_size"]),
                "strand_b_size": int(raw["strand_b_size"]),
                "diag": raw.get("diag", []),
                "self_connections": bool(raw["self_connections"]),
            },
        },
    }


def _stratified_subsample(
    subjects: list[dict[str, Any]],
    *,
    max_per_bucket: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Deterministically sample up to ``max_per_bucket`` per ``(origin_stratum, protected, is_terminal)``."""
    integer(max_per_bucket, 1, 10000)
    rng = Random(seed)
    buckets: dict[tuple[str, bool, bool], list[dict[str, Any]]] = {}
    for subj in subjects:
        is_terminal = int(subj.get("sample_tick", 0)) >= 4096
        key = (str(subj.get("origin_stratum", "unknown")), bool(subj.get("protected", False)), is_terminal)
        buckets.setdefault(key, []).append(subj)
    picked: list[dict[str, Any]] = []
    for key in sorted(buckets):
        pool = sorted(
            buckets[key],
            key=lambda s: (int(s.get("origin") or 0), int(s.get("sample_tick") or 0), int(s.get("uid") or 0), s["strands_sha256"]),
        )
        if len(pool) <= max_per_bucket:
            picked.extend(pool)
        else:
            picked.extend(rng.sample(pool, max_per_bucket))
    return picked


def load_evolved_handoff(
    handoff: dict[str, Any] | Path,
    *,
    max_per_bucket: int | None = None,
    sample_seed: int = DEFAULT_BASE_SEED,
) -> dict[str, Any]:
    """Load evolved ``self_connections=True`` vs ``False`` descendants from JSON or dict."""
    if isinstance(handoff, Path):
        data = json.loads(handoff.read_text(encoding="utf-8"))
    else:
        data = handoff
    require(isinstance(data, dict), "handoff payload must be a dict")
    if data.get("input_mode", "native_energy") != "native_energy":
        raise ValueError(f"handoff input_mode must be 'native_energy', got {data.get('input_mode')!r}")

    true_raw = data.get("self_connections_true", data.get("true", {}))
    false_raw = data.get("self_connections_false", data.get("false", {}))
    extinct_summary = data.get("extinct_origins_summary")

    # Support flat lists under "sampled_descendants" (eiel.sixrow_1024_handoff.v1)
    # or "descendants", split by self_connections.
    flat_key = None
    if not true_raw and not false_raw:
        if isinstance(data.get("sampled_descendants"), list):
            flat_key = "sampled_descendants"
        elif isinstance(data.get("descendants"), list):
            flat_key = "descendants"
    main_trajs = data.get("main_trajectories")
    if flat_key is not None:
        true_list = []
        false_list = []
        for entry in data[flat_key]:
            wrapped = _convert_flat_handoff_entry(entry)
            sc = bool(wrapped["agent"]["sixrow_weights"].get("self_connections", False))
            (true_list if sc else false_list).append(wrapped)
        true_raw = true_list
        false_raw = false_list

    true_subjects, true_counts = _collect_group_entries(true_raw, True)
    false_subjects, false_counts = _collect_group_entries(false_raw, False)

    # Preserve extra metadata from flat wrapped entries for deterministic stratification.
    if flat_key is not None:
        for subj, wrapped in zip(true_subjects, true_raw):
            subj["sample_tick"] = wrapped.get("sample_tick", 0)
            subj["protected"] = wrapped.get("protected", False)
            subj["extinct"] = wrapped.get("extinct", False)
        for subj, wrapped in zip(false_subjects, false_raw):
            subj["sample_tick"] = wrapped.get("sample_tick", 0)
            subj["protected"] = wrapped.get("protected", False)
            subj["extinct"] = wrapped.get("extinct", False)

    # Populate exact 1,024-origin cohort accounting when main_trajectories is present.
    if isinstance(main_trajs, list) and main_trajs:
        n_prot = sum(1 for row in main_trajs if row.get("protected"))
        for use_self, counts, suffix in ((True, true_counts, "true"), (False, false_counts, "false")):
            ext_n = sum(1 for row in main_trajs if row.get(f"extinct_terminal_{suffix}"))
            surv_n = len(main_trajs) - ext_n
            counts["cohort_origins_total"] = len(main_trajs)
            counts["surviving_origins"] = surv_n
            counts["extinct_origins"] = ext_n
            counts["random_protected_origins"] = n_prot
            counts["extinct_no_living_descendant"] = ext_n
        extinct_summary = {
            "cohort_origins_total": len(main_trajs),
            "self_connections_true_extinct_terminal": true_counts["extinct_origins"],
            "self_connections_true_surviving_terminal": true_counts["surviving_origins"],
            "self_connections_false_extinct_terminal": false_counts["extinct_origins"],
            "self_connections_false_surviving_terminal": false_counts["surviving_origins"],
            "random_protected_origins": n_prot,
        }

    # Record full pre-subsample stratum counts before optional deterministic subsampling.
    true_counts["pool_agents_before_subsample"] = len(true_subjects)
    false_counts["pool_agents_before_subsample"] = len(false_subjects)
    true_counts["pool_by_origin_stratum"] = dict(sorted(Counter(str(s["origin_stratum"]) for s in true_subjects).items()))
    false_counts["pool_by_origin_stratum"] = dict(sorted(Counter(str(s["origin_stratum"]) for s in false_subjects).items()))

    if max_per_bucket is not None:
        true_subjects = _stratified_subsample(true_subjects, max_per_bucket=max_per_bucket, seed=sample_seed + 1)
        false_subjects = _stratified_subsample(false_subjects, max_per_bucket=max_per_bucket, seed=sample_seed + 2)
    true_counts["evaluated_agents_after_subsample"] = len(true_subjects)
    false_counts["evaluated_agents_after_subsample"] = len(false_subjects)

    # Hard verification: zero external tables, <= 6 rows, matching self_connections flag.
    for subj in true_subjects:
        require(subj["net"]["self_connections"] is True, "self_connections_true subject flagged False")
        require(subj["rows"] <= MAX_ROWS, "self_connections_true subject exceeded 6 rows")
    for subj in false_subjects:
        require(subj["net"]["self_connections"] is False, "self_connections_false subject flagged True")
        require(not subj["net"]["has_nonzero_diag"], "self_connections_false subject has nonzero diag")
        require(subj["rows"] <= MAX_ROWS, "self_connections_false subject exceeded 6 rows")

    # Sort deterministically for canonical scientific_sha256.
    true_subjects.sort(key=lambda s: (str(s["arm"]), str(s["origin_stratum"]), s["origin"] or 0, s["uid"], s["strands_sha256"]))
    false_subjects.sort(key=lambda s: (str(s["arm"]), str(s["origin_stratum"]), s["origin"] or 0, s["uid"], s["strands_sha256"]))

    return {
        "schema_in": data.get("schema") or data.get("schema_version"),
        "source_scientific_sha256": data.get("scientific_sha256"),
        "n_origins": data.get("n_origins"),
        "horizon_ticks": data.get("horizon_ticks"),
        "self_connections_true": true_subjects,
        "self_connections_false": false_subjects,
        "origin_counts_true": true_counts,
        "origin_counts_false": false_counts,
        "extinct_origins_summary": extinct_summary,
    }


def _summarize_evolved_group(results: list[dict[str, Any]], origin_counts: dict[str, Any]) -> dict[str, Any]:
    n = len(results)
    if n == 0:
        return {
            "n_agents": 0,
            "origin_counts": origin_counts,
            "status": "no_live_descendants_evaluated",
            "diag_nonzero_count": 0,
            "qualifying_native_confidence_count": 0,
            "qualifying_native_confidence_cp95": None,
            "by_stratum": {},
            "by_arm": {},
            "metrics": None,
        }
    diag_nz = sum(1 for r in results if r["meta"]["has_nonzero_diag"])
    qual = sum(1 for r in results if r["meets_native_confidence_criteria"])
    rc_accs = [r["regimes"]["repeated_consistent"]["native_7action"]["mean_accuracy"] for r in results]
    sc_uncond = [
        r["regimes"]["single_contradiction"]["native_7action"]["unconditional_glitch_resistance_count"]
        / r["regimes"]["single_contradiction"]["native_7action"]["panels"]
        for r in results
    ]
    sc_est = [
        r["regimes"]["single_contradiction"]["native_7action"]["established_glitch_resistance_rate"]
        for r in results
    ]
    sc_bidir = sum(1 for r in results if r["regimes"]["single_contradiction"]["native_7action"]["bidirectional_glitch_resistance"])
    su_bidir = sum(1 for r in results if r["regimes"]["sustained_contradiction"]["native_7action"]["bidirectional_reversal"])
    su_lats = [
        r["regimes"]["sustained_contradiction"]["native_7action"]["mean_reversal_latency_ticks"]
        for r in results
        if r["regimes"]["sustained_contradiction"]["native_7action"]["mean_reversal_latency_ticks"] is not None
    ]
    su_post = [r["regimes"]["sustained_contradiction"]["native_7action"]["mean_post_switch_accuracy"] for r in results]
    cf_net = [r["regimes"]["costly_foraging"]["mean_net_energy"] for r in results]
    cf_prof = sum(1 for r in results if r["regimes"]["costly_foraging"]["mean_net_energy"] > 0.0)
    rc_off = [r["regimes"]["repeated_consistent"]["controller_offset"]["mean_accuracy"] for r in results]
    sc_off_bidir = sum(1 for r in results if r["regimes"]["single_contradiction"]["controller_offset"]["bidirectional_glitch_resistance"])
    su_off_bidir = sum(1 for r in results if r["regimes"]["sustained_contradiction"]["controller_offset"]["bidirectional_reversal"])
    triv_count = sum(1 for r in results if r["regimes"]["repeated_consistent"]["native_7action"]["trivial_constant_artifact"])
    diag_nz_qual = sum(1 for r in results if r["meta"]["has_nonzero_diag"] and r["meets_native_confidence_criteria"])

    by_stratum: dict[str, dict[str, Any]] = {}
    for s_name in sorted({str(r["meta"]["origin_stratum"]) for r in results}):
        sub = [r for r in results if str(r["meta"]["origin_stratum"]) == s_name]
        by_stratum[s_name] = {
            "n_agents": len(sub),
            "diag_nonzero_count": sum(1 for r in sub if r["meta"]["has_nonzero_diag"]),
            "qualifying_native_confidence_count": sum(1 for r in sub if r["meets_native_confidence_criteria"]),
            "mean_rc_accuracy": _mean([r["regimes"]["repeated_consistent"]["native_7action"]["mean_accuracy"] for r in sub]),
            "mean_foraging_net_energy": _mean([r["regimes"]["costly_foraging"]["mean_net_energy"] for r in sub]),
            "bidirectional_glitch_resistance_count": sum(
                1 for r in sub if r["regimes"]["single_contradiction"]["native_7action"]["bidirectional_glitch_resistance"]
            ),
            "bidirectional_reversal_count": sum(
                1 for r in sub if r["regimes"]["sustained_contradiction"]["native_7action"]["bidirectional_reversal"]
            ),
        }

    by_arm: dict[str, dict[str, Any]] = {}
    for a_name in sorted({str(r["meta"]["arm"]) for r in results}):
        sub = [r for r in results if str(r["meta"]["arm"]) == a_name]
        by_arm[a_name] = {
            "n_agents": len(sub),
            "diag_nonzero_count": sum(1 for r in sub if r["meta"]["has_nonzero_diag"]),
            "qualifying_native_confidence_count": sum(1 for r in sub if r["meets_native_confidence_criteria"]),
            "mean_rc_accuracy": _mean([r["regimes"]["repeated_consistent"]["native_7action"]["mean_accuracy"] for r in sub]),
            "mean_foraging_net_energy": _mean([r["regimes"]["costly_foraging"]["mean_net_energy"] for r in sub]),
            "profitable_agents_count": sum(1 for r in sub if r["regimes"]["costly_foraging"]["mean_net_energy"] > 0.0),
        }

    return {
        "n_agents": n,
        "origin_counts": origin_counts,
        "status": "evaluated",
        "diag_nonzero_count": diag_nz,
        "diag_nonzero_cp95": _cp_bounds(diag_nz, n),
        "trivial_constant_artifact_count": triv_count,
        "qualifying_native_confidence_count": qual,
        "qualifying_native_confidence_cp95": _cp_bounds(qual, n),
        "diag_nonzero_qualifying_count": diag_nz_qual,
        "by_stratum": by_stratum,
        "by_arm": by_arm,
        "metrics": {
            "repeated_consistent_mean_accuracy": _mean(rc_accs),
            "repeated_consistent_controller_offset_mean_accuracy": _mean(rc_off),
            "single_contradiction_mean_uncond_resistance": _mean(sc_uncond),
            "single_contradiction_mean_est_resistance": _mean(sc_est),
            "bidirectional_glitch_resistance_count": sc_bidir,
            "bidirectional_glitch_resistance_offset_count": sc_off_bidir,
            "bidirectional_reversal_count": su_bidir,
            "bidirectional_reversal_offset_count": su_off_bidir,
            "mean_reversal_latency_ticks": _mean(su_lats) if su_lats else None,
            "mean_post_switch_accuracy": _mean(su_post),
            "costly_foraging_mean_net_energy": _mean(cf_net),
            "costly_foraging_std_net_energy": _std(cf_net),
            "costly_foraging_profitable_agents_count": cf_prof,
            "costly_foraging_profitable_agents_cp95": _cp_bounds(cf_prof, n),
            "max_agent_foraging_net_energy": max(cf_net),
            "min_agent_foraging_net_energy": min(cf_net),
        },
    }


def _collect_counterexamples(
    baseline_results: dict[str, dict[str, Any]],
    evolved_true_results: list[dict[str, Any]],
    evolved_false_results: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    acc_rc = baseline_results["native_1row_diag_accumulator"]["regimes"]["repeated_consistent"]["native_7action"]
    if acc_rc["trivial_constant_artifact"]:
        items.append({
            "kind": "dc_saturation_artifact",
            "subject": "native_1row_diag_accumulator",
            "classification": CLASSIFICATION_DIAGNOSTIC,
            "detail": (
                f"diag=+1 accumulator on strictly positive living energy E_t>0 achieves "
                f"good_acc={acc_rc['good_patch_accuracy']:.3f}, spoiled_acc={acc_rc['spoiled_patch_accuracy']:.3f}; "
                "high glitch resistance on good patches is constant-sign saturation, NOT confidence."
            ),
        })
    alt_rc = baseline_results["native_1row_diag_alternator"]["regimes"]["repeated_consistent"]["native_7action"]
    items.append({
        "kind": "even_odd_parity_artifact",
        "subject": "native_1row_diag_alternator",
        "classification": CLASSIFICATION_DIAGNOSTIC,
        "detail": (
            f"diag=-1 alternating sum produces good_acc={alt_rc['good_patch_accuracy']:.3f}, "
            f"spoiled_acc={alt_rc['spoiled_patch_accuracy']:.3f} due to alternating +/-E_0 parity on spoiled patches."
        ),
    })
    diff_sc = baseline_results["native_2row_energy_diff"]["regimes"]["single_contradiction"]["native_7action"]
    items.append({
        "kind": "zero_hysteresis_reactivity",
        "subject": "native_2row_energy_diff",
        "classification": CLASSIFICATION_DIAGNOSTIC,
        "detail": (
            f"2-row j<i energy-diff achieves established_glitch_resistance="
            f"{diff_sc['established_glitch_resisted']}/{diff_sc['established_glitch_denominator']} "
            "(flips immediately on every 1-tick contradiction)."
        ),
    })
    hyst_cf = baseline_results["native_multi_row_hysteresis"]["regimes"]["costly_foraging"]
    items.append({
        "kind": "startup_transient_and_post_rest_blanking",
        "subject": "native_multi_row_hysteresis",
        "classification": CLASSIFICATION_DIAGNOSTIC,
        "detail": (
            "6-row CIC sliding delta cancels E_0 exactly at t=4 (t=0..3 startup transient), "
            "but in closed-loop foraging resting emits dE=0 so r5 decays to 0 after 3 Rest ticks; "
            f"good_init_mean_net_energy={hyst_cf['good_init_mean_net_energy']:.2f}, "
            f"spoiled_init_mean_net_energy={hyst_cf['spoiled_init_mean_net_energy']:.2f}."
        ),
    })
    for r in evolved_true_results:
        if r["meta"]["has_nonzero_diag"] and r["regimes"]["repeated_consistent"]["native_7action"]["trivial_constant_artifact"]:
            items.append({
                "kind": "evolved_diag_nonzero_but_constant_behavior",
                "subject": r["meta"]["label"],
                "classification": CLASSIFICATION_EVOLVED,
                "detail": (
                    f"Evolved descendant carries nonzero diag={r['meta']['diag']} yet produces constant "
                    "native_7action behavior across balanced good and spoiled panels."
                ),
            })
            if len(items) >= 12:
                break
    for r in evolved_false_results:
        if r["regimes"]["single_contradiction"]["native_7action"]["bidirectional_glitch_resistance"]:
            items.append({
                "kind": "strict_dag_glitch_resistance_observed",
                "subject": r["meta"]["label"],
                "classification": CLASSIFICATION_EVOLVED,
                "detail": "Self-connections=False descendant showed bidirectional glitch resistance without diag!=0.",
            })
            if len(items) >= 16:
                break
    return items


def _build_verdict(
    baseline_results: dict[str, dict[str, Any]],
    summary_true: dict[str, Any],
    summary_false: dict[str, Any],
) -> dict[str, Any]:
    diag_hyst_ok = baseline_results["native_multi_row_hysteresis"]["meets_native_confidence_criteria"]
    diag_hyst_sc = baseline_results["native_multi_row_hysteresis"]["regimes"]["single_contradiction"]["native_7action"]
    diag_hyst_su = baseline_results["native_multi_row_hysteresis"]["regimes"]["sustained_contradiction"]["native_7action"]
    diag_hyst_cf = baseline_results["native_multi_row_hysteresis"]["regimes"]["costly_foraging"]
    n_true = summary_true["n_agents"]
    n_false = summary_false["n_agents"]
    q_true = summary_true["qualifying_native_confidence_count"]
    q_false = summary_false["qualifying_native_confidence_count"]
    evolved_evaluated = (n_true > 0 or n_false > 0)

    if not evolved_evaluated:
        evolved_verdict = "not_evaluated_no_evolved_handoff"
    elif q_true == 0:
        evolved_verdict = "not_demonstrated"
    elif q_true > 0 and (
        summary_false["n_agents"] == 0
        or (q_true / n_true) <= (q_false / n_false)
        or (
            summary_true["metrics"]["costly_foraging_mean_net_energy"]
            <= summary_false["metrics"]["costly_foraging_mean_net_energy"]
        )
    ):
        evolved_verdict = "observed_but_not_exceeding_self_connections_false_control"
    else:
        evolved_verdict = "preliminary_positive_signal_requires_independent_replication"

    return {
        "diagnostic_potential_only": True,
        "diagnostic_hysteresis_meets_criteria": diag_hyst_ok,
        "diagnostic_hysteresis_glitch_resistance": (
            f"{diag_hyst_sc['established_glitch_resisted']}/{diag_hyst_sc['established_glitch_denominator']}"
        ),
        "diagnostic_hysteresis_reversal_sensitivity": (
            f"{diag_hyst_su['sustained_reversal_count']}/{diag_hyst_su['panels']}"
        ),
        "diagnostic_hysteresis_mean_latency_ticks": diag_hyst_su["mean_reversal_latency_ticks"],
        "diagnostic_hysteresis_mean_foraging_net_energy": diag_hyst_cf["mean_net_energy"],
        "evolved_capability_verdict": evolved_verdict,
        "evolved_confidence_demonstrated": bool(evolved_evaluated and q_true > 0 and evolved_verdict.startswith("preliminary_")),
        "evolved_learning_or_intelligence_claimed": False,
        "statement": (
            "Diagnostic <=6-row native_energy circuits establish representability (not evolution): "
            "6-row j<=i CIC sliding energy-delta hysteresis resists single contradictions while "
            "reversing on sustained contradictions, whereas 2-row j<i energy-diff has zero glitch "
            "resistance, diag=+1 saturates positively on living energy E_t>0, and diag=-1 exhibits "
            "even/odd parity artifacts. "
            f"Evolved verdict: {evolved_verdict} "
            f"(self_connections=True qualifying={q_true}/{n_true}, "
            f"self_connections=False qualifying={q_false}/{n_false})."
        ),
    }


def _verify_cic_cancellation_theorem(baseline_hyst: dict[str, Any]) -> dict[str, Any]:
    """Verify exact t=4 startup E_0 cancellation of ``native_multi_row_hysteresis``."""
    net = baseline_hyst["net"]
    e0 = 120
    deltas = [7, 7, 7, 7, -9, 7, 7, 7, -9, -9, -9, -9]
    e = e0
    h = [0] * 6
    hist_d: list[int] = []
    trace: list[dict[str, Any]] = []
    for t, d in enumerate(deltas):
        e += d
        hist_d.append(d)
        h = apply_native_net(net, h, e)
        expected_r5 = sum(hist_d[t - 3 : t]) if t >= 4 else None
        if t >= 4:
            require(h[5] == expected_r5, f"CIC mismatch at t={t}: h[5]={h[5]} != {expected_r5}")
        trace.append({"t": t, "dE": d, "r5": h[5], "expected_exact_3tick_sum": expected_r5})
    return {
        "e0": e0,
        "exact_startup_cancellation_at_t_step": 4,  # cancelled at apply_net step t=4 (5th call)
        "holds_for_all_post_startup_steps": True,
        "peak_abs_r5": max(abs(row["r5"]) for row in trace),
        "never_clipped_at_1023": all(abs(row["r5"]) < STATE_CLIP for row in trace),
        "trace": trace,
    }


# ---------------------------------------------------------------------------
# Public runner & CLI
# ---------------------------------------------------------------------------

def run_study(
    *,
    handoff: dict[str, Any] | Path | None = None,
    panels: int = DEFAULT_PANELS,
    base_seed: int = DEFAULT_BASE_SEED,
    max_per_bucket: int | None = None,
) -> dict[str, Any]:
    """Run the complete Step 5 native <=6-row confidence evaluation."""
    t0 = time.perf_counter()
    integer(panels, MIN_PANELS, 5000)
    integer(base_seed, 1, 2**31 - 1)

    baselines = build_diagnostic_baselines()
    panel_sets = {r: _generate_panels(r, panels, base_seed) for r in REGIMES}

    baseline_results: dict[str, dict[str, Any]] = {}
    for name in BASELINE_NAMES:
        baseline_results[name] = evaluate_subject(baselines[name], panel_sets)

    cic_theorem = _verify_cic_cancellation_theorem(baselines["native_multi_row_hysteresis"])

    evolved_true_results: list[dict[str, Any]] = []
    evolved_false_results: list[dict[str, Any]] = []
    handoff_meta: dict[str, Any] | None = None
    origin_counts_true: dict[str, Any] = {}
    origin_counts_false: dict[str, Any] = {}
    if handoff is not None:
        loaded = load_evolved_handoff(handoff, max_per_bucket=max_per_bucket, sample_seed=base_seed)
        origin_counts_true = loaded["origin_counts_true"]
        origin_counts_false = loaded["origin_counts_false"]
        handoff_meta = {
            "schema_in": loaded["schema_in"],
            "source_scientific_sha256": loaded["source_scientific_sha256"],
            "n_origins": loaded["n_origins"],
            "horizon_ticks": loaded["horizon_ticks"],
            "extinct_origins_summary": loaded["extinct_origins_summary"],
            "max_per_bucket": max_per_bucket,
        }
        evolved_true_results = [evaluate_subject(s, panel_sets) for s in loaded["self_connections_true"]]
        evolved_false_results = [evaluate_subject(s, panel_sets) for s in loaded["self_connections_false"]]

    summary_true = _summarize_evolved_group(evolved_true_results, origin_counts_true)
    summary_false = _summarize_evolved_group(evolved_false_results, origin_counts_false)

    paired_delta: dict[str, Any] | None = None
    if summary_true["metrics"] is not None and summary_false["metrics"] is not None:
        mt = summary_true["metrics"]
        mf = summary_false["metrics"]
        paired_delta = {
            "repeated_consistent_mean_accuracy_delta": mt["repeated_consistent_mean_accuracy"] - mf["repeated_consistent_mean_accuracy"],
            "single_contradiction_est_resistance_delta": mt["single_contradiction_mean_est_resistance"] - mf["single_contradiction_mean_est_resistance"],
            "costly_foraging_mean_net_energy_delta": mt["costly_foraging_mean_net_energy"] - mf["costly_foraging_mean_net_energy"],
            "qualifying_count_delta": summary_true["qualifying_native_confidence_count"] - summary_false["qualifying_native_confidence_count"],
            "diag_nonzero_count_delta": summary_true["diag_nonzero_count"] - summary_false["diag_nonzero_count"],
        }

    counterexamples = _collect_counterexamples(baseline_results, evolved_true_results, evolved_false_results)
    verdict = _build_verdict(baseline_results, summary_true, summary_false)

    # Privacy-safe scientific body: strictly zero timings, timestamps, or host paths.
    scientific_body: dict[str, Any] = {
        "schema": SCHEMA,
        "execution_authority": False,
        "experimental_status": "unqualified",
        "erg_commissioned": False,
        "max_rows": MAX_ROWS,
        "input_mode": "native_energy",
        "externally_supplied_computation": False,
        "native_sensors_unchanged": True,
        "external_computation": None,
        "zero_external_tables": True,
        "zero_hidden_layers": True,
        "design": {
            "panels_per_regime": panels,
            "base_seed": base_seed,
            "regimes": list(REGIMES),
            "resist_window_after_glitch": RESIST_WINDOW_AFTER_GLITCH,
            "reversal_window_after_switch": REVERSAL_WINDOW_AFTER_SWITCH,
            "reversal_hold_ticks": REVERSAL_HOLD_TICKS,
            "native_energy_physics": {
                "upkeep_per_tick": -1,
                "rest_net_energy": 0,
                "move_cost": 1,
                "move_net_energy": -2,
                "good_gather_net": "uptake - 1",
                "spoiled_gather_net": "-uptake - 1",
                "uptake_range_open_loop": [7, 10],
                "feature_8": "clamp_i8(scent / 4 - 16)",
                "remember_input": "end_of_tick_integer_energy",
            },
        },
        "handoff_provenance": handoff_meta,
        "diagnostic_baselines_meta": {
            name: {
                "classification": baselines[name]["classification"],
                "inside_evolving_population": baselines[name]["inside_evolving_population"],
                "evolved_through_selection": baselines[name]["evolved_through_selection"],
                "rows": baselines[name]["rows"],
                "diag": baselines[name]["diag"],
                "self_connections_required": baselines[name]["self_connections_required"],
                "representable_under_self_connections_false": baselines[name]["representable_under_self_connections_false"],
                "representable_under_self_connections_true": baselines[name]["representable_under_self_connections_true"],
                "nonzero_alleles": baselines[name]["nonzero_alleles"],
                "description": baselines[name]["description"],
                "known_artifact_notes": baselines[name]["known_artifact_notes"],
                "strands_sha256": baselines[name]["strands_sha256"],
            }
            for name in BASELINE_NAMES
        },
        "diagnostic_baselines": baseline_results,
        "cic_cancellation_theorem": cic_theorem,
        "evolved_comparison": {
            "self_connections_true_summary": summary_true,
            "self_connections_false_summary": summary_false,
            "paired_delta_true_minus_false": paired_delta,
            "self_connections_true_agents": evolved_true_results,
            "self_connections_false_agents": evolved_false_results,
        },
        "counterexamples": counterexamples,
        "verdict": verdict,
    }
    sci_hash = digest(scientific_body)
    exec_meta = {
        "elapsed_seconds": time.perf_counter() - t0,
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
    parser = argparse.ArgumentParser(description="Run Step 5 native <=6-row confidence evaluation.")
    parser.add_argument("--handoff", type=Path, default=None, help="Optional JSON handoff of evolved descendants.")
    parser.add_argument("--panels", type=int, default=DEFAULT_PANELS, help="Held-out panels per regime (>=100).")
    parser.add_argument("--seed", type=int, default=DEFAULT_BASE_SEED, help="Deterministic panel RNG seed.")
    parser.add_argument("--max-per-bucket", type=int, default=None, help="Optional cap per (stratum, protected, terminal) bucket.")
    parser.add_argument("--out", type=Path, default=None, help="Optional output JSON path.")
    args = parser.parse_args()
    report = run_study(handoff=args.handoff, panels=args.panels, base_seed=args.seed, max_per_bucket=args.max_per_bucket)
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.out is not None:
        args.out.write_text(text, encoding="utf-8")
    else:
        print(text)


if __name__ == "__main__":
    main()
