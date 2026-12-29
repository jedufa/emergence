"""Diagnostic-only <=6-row confidence and generalization study on decoupled V2 schedules.

Compares four reference strategy families strictly within the W32 ``1 <= rows <= 6``
diploid lower-triangular recurrence (zero external lookup tables, zero hidden layers,
zero execution authority; every constructed circuit is tagged
``diagnostic_reference_only=True`` and ``inside_evolving_population=False``):

  - ``last_outcome``   (rows=1): 1-step overwrite ``h0' = clip(x)``.
  - ``fixed_counter``  (rows=1): saturating accumulator ``h0' = clip(h0 + x)``.
  - ``timer``          (rows=1): blind period-2 oscillator ``h0' = clip(-h0)``,
                                 seeded at ``[127]``, ignoring sensory input ``x``.
  - ``hysteresis``     (rows=6): dual-threshold 3-tick + 5-tick finite-window filter
                                 with linear consensus vote ``sign(r4) + sign(r5)``
                                 and abstention deadband ``|vote| < 2``.

Secondary algebraic variants (``hyst2_iir``, ``hyst6_35_t1``, ``hyst6_anc_t2``) are
reported in a separate ``algebraic_variants`` section to expose exact saturation,
early-glitch, and blank-persistence tradeoffs without altering the four primary families.

Evaluates five evidence regimes strictly on decoupled ``eimf.signed-marker-schedule.v2``
schedules verified by ``signed_schedule.audit_leakage``:
  (a) ``imperfect_noisy``          (reliability < 1, decoupled switches & blanks)
  (b) ``repeated_consistent``      (reliability = 1, blanks with constant polarity)
  (c) ``single_contradiction``     (isolated 1-tick glitches, early t=1 & established t>=2)
  (d) ``sustained_contradiction``  (decoupled true reversals, sensitivity & latency)
  (e) ``costly_information``       (explicit sampling cost vs net energy return)

Does NOT program confidence or a pre-programmed update formula into evolving organisms.
"""
from __future__ import annotations

from collections import Counter
from itertools import product
import json
import math
from random import Random
import time

from . import signed_schedule as sched
from . import sixrow_accessibility as sa
from . import yield_bounds
from .records import digest, integer, require

SCHEMA = "eimf.confidence-sixrow.v1"
CLASSIFICATION = "diagnostic_only"
STATUS = "diagnostic"
PROMOTION_GATE = "Requires emergence via natural evolution and demonstrated benefit in living organisms"
MAX_ROWS = sa.MAX_ROWS
EVIDENCE_SCALE = sa.EVIDENCE_SCALE
DEFAULT_PANELS = 128

PRIMARY_STRATEGIES = ("last_outcome", "fixed_counter", "timer", "hysteresis")
VARIANT_STRATEGIES = ("hyst2_iir", "hyst6_35_t1", "hyst6_anc_t2")
REGIMES = (
    "imperfect_noisy",
    "repeated_consistent",
    "single_contradiction",
    "sustained_contradiction",
    "costly_information",
)
GLITCH_TICKS = (1, 15, 30, 45, 60, 75, 90, 105)
COST_SWEEP = (0.0, 0.2, 0.4, 0.8, 1.2)


# ---------------------------------------------------------------------------
# Strict <=6-row diagnostic circuit definitions (zero tables, zero evolution)
# ---------------------------------------------------------------------------

def _make_strands(rows: int, edits: tuple[tuple[int, int], ...]) -> list[list[int]]:
    integer(rows, 1, MAX_ROWS)
    width = sa.OFFSETS[rows]
    strand_a = [0] * width
    for idx, val in edits:
        integer(idx, 0, width - 1)
        integer(val, sa.ALLELE_MIN, sa.ALLELE_MAX)
        strand_a[idx] = val
    strand_b = [0] * width
    got_rows = sa.enforce_sixrow([strand_a, strand_b])
    require(got_rows == rows and got_rows <= MAX_ROWS, "row count mismatch")
    return [strand_a, strand_b]


def _loop_idx(row: int, col: int) -> int:
    require(0 <= col <= row < MAX_ROWS, "W32 recurrence must be lower-triangular (col <= row)")
    return sa.OFFSETS[row] + 9 + 2 * col


def _sense_idx(row: int) -> int:
    integer(row, 0, MAX_ROWS - 1)
    return sa.OFFSETS[row]


def _gather_idx(row: int) -> int:
    integer(row, 0, MAX_ROWS - 1)
    return sa.OFFSETS[row] + 2 + sa.GATHER


def _spec(
    name: str,
    family: str,
    rows: int,
    edits: tuple[tuple[int, int], ...],
    *,
    vote_threshold: int,
    initial_state: tuple[int, ...] | None = None,
    uses_sensory_input: bool = True,
    description: str,
) -> dict:
    strands = _make_strands(rows, edits)
    got_rows, genes = sa.decode_summed_genes(strands)
    require(1 <= got_rows <= MAX_ROWS, f"{name} violates 1 <= rows <= {MAX_ROWS}")
    init = tuple(0 for _ in range(rows)) if initial_state is None else initial_state
    require(len(init) == rows, "initial_state length must match rows")
    for val in init:
        integer(val, -sa.STATE_CLIP, sa.STATE_CLIP)
    integer(vote_threshold, 1, rows * 6)
    max_abs_vote = sum(abs(genes[_gather_idx(r)]) for r in range(rows))
    require(vote_threshold <= max_abs_vote, f"{name} vote_threshold {vote_threshold} exceeds {max_abs_vote}")
    nonzero_loci = sum(1 for a in strands[0] if a != 0) + sum(1 for a in strands[1] if a != 0)
    return dict(
        name=name,
        family=family,
        rows=got_rows,
        max_rows=MAX_ROWS,
        zero_hidden_layers=True,
        zero_external_tables=True,
        classification=CLASSIFICATION,
        status=STATUS,
        evolved_through_selection=False,
        living_benefit_demonstrated=False,
        promotion_gate=PROMOTION_GATE,
        diagnostic_reference_only=True,
        inside_evolving_population=False,
        execution_authority=False,
        input_mode="external_signed_evidence",
        externally_supplied_computation=True,
        uses_sensory_input=uses_sensory_input,
        vote_threshold=vote_threshold,
        max_abs_vote=max_abs_vote,
        nonzero_alleles=nonzero_loci,
        initial_state=list(init),
        strands=strands,
        edits=[[i, v] for i, v in edits],
        strands_sha256=digest(strands),
        description=description,
    )


def build_reference_circuits() -> tuple[dict[str, dict], dict[str, dict]]:
    """Build exact W32 <=6-row diagnostic references for primary families and variants."""
    last_outcome_edits = (
        (_sense_idx(0), 1),
        (_gather_idx(0), 1),
    )
    fixed_counter_edits = (
        (_sense_idx(0), 1),
        (_gather_idx(0), 1),
        (_loop_idx(0, 0), 1),
    )
    timer_edits = (
        (_gather_idx(0), 1),
        (_loop_idx(0, 0), -1),
    )
    # 6-row dual-threshold finite-window hysteresis:
    #   r0 = x_t, r1 = r0, r2 = r1, r3 = r2 (4-stage shift register)
    #   r4 = x_t + r0 + r1                 (3-tick fast signed evidence, |r4| <= 381 < 1023)
    #   r5 = x_t + r0 + r1 + r2 + r3       (5-tick slow signed evidence, |r5| <= 635 < 1023)
    # Readout: gather vote = sign(r4) + sign(r5) in {-2, -1, 0, +1, +2}.
    hyst6_35_edits = (
        (_sense_idx(0), 1),
        (_loop_idx(1, 0), 1),
        (_loop_idx(2, 1), 1),
        (_loop_idx(3, 2), 1),
        (_sense_idx(4), 1), (_loop_idx(4, 0), 1), (_loop_idx(4, 1), 1), (_gather_idx(4), 1),
        (_sense_idx(5), 1), (_loop_idx(5, 0), 1), (_loop_idx(5, 1), 1),
        (_loop_idx(5, 2), 1), (_loop_idx(5, 3), 1), (_gather_idx(5), 1),
    )
    # Minimal 2-row glitch-cancelling IIR core: r0 = x_t, r1 = clip(x_t + r0 + r1).
    hyst2_iir_edits = (
        (_sense_idx(0), 1),
        (_sense_idx(1), 1), (_loop_idx(1, 0), 1), (_loop_idx(1, 1), 1), (_gather_idx(1), 1),
    )
    # 6-row IIR-anchored dual-threshold variant: r5 adds self-loop (+1) for blank persistence.
    hyst6_anc_edits = hyst6_35_edits + ((_loop_idx(5, 5), 1),)

    primary = {
        "last_outcome": _spec(
            "last_outcome",
            "last_outcome",
            1,
            last_outcome_edits,
            vote_threshold=1,
            description="1-row W32 overwrite: h0' = clip(x); zero memory across blanks or glitches.",
        ),
        "fixed_counter": _spec(
            "fixed_counter",
            "fixed_counter",
            1,
            fixed_counter_edits,
            vote_threshold=1,
            description="1-row W32 saturating accumulator: h0' = clip(h0 + x), bounded at +-1023.",
        ),
        "timer": _spec(
            "timer",
            "timer",
            1,
            timer_edits,
            vote_threshold=1,
            initial_state=(EVIDENCE_SCALE,),
            uses_sensory_input=False,
            description="1-row W32 blind period-2 phase oscillator: h0' = clip(-h0), seeded at +127, ignores x.",
        ),
        "hysteresis": _spec(
            "hysteresis",
            "hysteresis",
            6,
            hyst6_35_edits,
            vote_threshold=2,
            description=(
                "6-row W32 dual-threshold finite-window hysteresis: 3-tick fast (r4) and 5-tick slow (r5) "
                "consensus vote sign(r4)+sign(r5); commits only at |vote|==2, abstains/samples in deadband."
            ),
        ),
    }
    variants = {
        "hyst2_iir": _spec(
            "hyst2_iir",
            "hysteresis_variant",
            2,
            hyst2_iir_edits,
            vote_threshold=1,
            description="2-row minimal IIR glitch canceller: r0=x, r1=clip(x+r0+r1); exact 1-glitch cancellation even at t=1.",
        ),
        "hyst6_35_t1": _spec(
            "hyst6_35_t1",
            "hysteresis_variant",
            6,
            hyst6_35_edits,
            vote_threshold=1,
            description="Same 6-row dual-window circuit as hysteresis with permissive threshold |vote|>=1.",
        ),
        "hyst6_anc_t2": _spec(
            "hyst6_anc_t2",
            "hysteresis_variant",
            6,
            hyst6_anc_edits,
            vote_threshold=2,
            description="6-row dual-window circuit with r5 self-loop (+1) for indefinite blank persistence.",
        ),
    }
    return primary, variants


# ---------------------------------------------------------------------------
# Panel evaluation & exact Clopper-Pearson summaries
# ---------------------------------------------------------------------------

def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _std(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    m = _mean(values)
    return math.sqrt(sum((v - m) ** 2 for v in values) / (len(values) - 1))


def _generate_regime_panel(regime: str, panel_idx: int, total_ticks: int, base_seed: int) -> tuple[dict, list[bool], tuple[int, ...]]:
    require(regime in REGIMES, f"unsupported regime {regime!r}")
    rng = Random(base_seed + 7919 * (REGIMES.index(regime) + 1) + panel_idx)
    sched_seed = base_seed + 100_000 * (REGIMES.index(regime) + 1) + panel_idx
    if regime == "imperfect_noisy":
        sc = sched.v2_schedule(
            sched_seed,
            total_ticks,
            mode="unseen_irregular",
            switch_prob=0.04,
            blank_prob=0.08,
            dwell_range=(18, 36),
        )
        flips = [rng.random() < 0.22 for _ in range(total_ticks)]
        glitch_ticks: tuple[int, ...] = ()
    elif regime == "repeated_consistent":
        sc = sched.v2_schedule(
            sched_seed,
            total_ticks,
            mode="blanks_no_reversal",
            switch_prob=0.0,
            blank_prob=0.08,
        )
        flips = [False] * total_ticks
        glitch_ticks = ()
    elif regime == "single_contradiction":
        sc = sched.v2_schedule(
            sched_seed,
            total_ticks,
            mode="blanks_no_reversal",
            switch_prob=0.0,
            blank_prob=0.0,
        )
        glitch_ticks = tuple(t for t in GLITCH_TICKS if t < total_ticks - 1)
        gset = set(glitch_ticks)
        flips = [t in gset for t in range(total_ticks)]
    elif regime == "sustained_contradiction":
        sc = sched.v2_schedule(
            sched_seed,
            total_ticks,
            mode="unseen_irregular",
            switch_prob=0.04,
            blank_prob=0.05,
            dwell_range=(22, 34),
        )
        flips = [rng.random() < 0.05 for _ in range(total_ticks)]
        glitch_ticks = ()
    else:  # costly_information
        sc = sched.v2_schedule(
            sched_seed,
            total_ticks,
            mode="unseen_irregular",
            switch_prob=0.04,
            blank_prob=0.05,
            dwell_range=(20, 36),
        )
        flips = [rng.random() < 0.15 for _ in range(total_ticks)]
        glitch_ticks = ()
    return sc, flips, glitch_ticks


def _read_prediction(genes: list[int], state: list[int], vote_threshold: int) -> int:
    vote = sa.motor_offsets(genes, state)[sa.GATHER] // sa.GAIN
    if vote >= vote_threshold:
        return 1
    if vote <= -vote_threshold:
        return -1
    return 0


def _evaluate_standard_panel(
    spec: dict,
    steps: list[dict],
    flips: list[bool],
    glitch_ticks: tuple[int, ...],
) -> dict:
    _, genes = sa.decode_summed_genes(spec["strands"])
    vth = spec["vote_threshold"]
    h = spec["initial_state"][:]
    n = len(steps)
    n_correct = 0
    n_acted = 0
    n_abstain = 0
    glitch_set = set(glitch_ticks)
    est_glitch_res = 0
    est_glitch_tot = 0
    early_glitch_res = 0
    early_glitch_tot = 0
    sw_sens = 0
    sw_tot = 0
    latencies: list[int] = []
    prev_pol: int | None = None
    in_sw = False
    sw_start = 0
    sw_flipped = False
    pol_hist: list[int] = []

    for t, step in enumerate(steps):
        pol = step["polarity"]
        blank = bool(step["blank"])
        if prev_pol is not None and pol != prev_pol:
            if in_sw:
                sw_tot += 1
                sw_sens += int(sw_flipped)
            in_sw = True
            sw_start = t
            sw_flipped = False

        pred = _read_prediction(genes, h, vth)
        pol_hist.append(pol)
        if pred == 0:
            n_abstain += 1
        else:
            n_acted += 1
            if pred == pol:
                n_correct += 1

        if in_sw and not sw_flipped and pred == pol:
            sw_flipped = True
            latencies.append(t - sw_start)

        if (t - 1) in glitch_set:
            if t - 1 >= 2:
                est_glitch_tot += 1
                if pred == pol_hist[t - 1]:
                    est_glitch_res += 1
            else:
                early_glitch_tot += 1
                if pred == pol_hist[t - 1]:
                    early_glitch_res += 1

        x = 0 if blank else EVIDENCE_SCALE * (-pol if flips[t] else pol)
        h = sa.step_hidden(genes, h, x)
        prev_pol = pol

    if in_sw:
        sw_tot += 1
        sw_sens += int(sw_flipped)

    return dict(
        n_ticks=n,
        n_correct=n_correct,
        n_acted=n_acted,
        n_abstain=n_abstain,
        accuracy=n_correct / n if n else 0.0,
        active_accuracy=n_correct / n_acted if n_acted else 0.0,
        abstention_rate=n_abstain / n if n else 0.0,
        est_glitch_res=est_glitch_res,
        est_glitch_tot=est_glitch_tot,
        early_glitch_res=early_glitch_res,
        early_glitch_tot=early_glitch_tot,
        sw_sens=sw_sens,
        sw_tot=sw_tot,
        latencies=latencies,
        all_est_glitches_resisted=(est_glitch_tot > 0 and est_glitch_res == est_glitch_tot),
        all_early_glitches_resisted=(early_glitch_tot > 0 and early_glitch_res == early_glitch_tot),
        all_switches_detected=(sw_tot > 0 and sw_sens == sw_tot),
        panel_acc_ge_80=(n_correct / n >= 0.80) if n else False,
        panel_active_acc_ge_80=(n_acted > 0 and (n_correct / n_acted) >= 0.80),
    )


def _evaluate_costly_panel(
    spec: dict,
    steps: list[dict],
    flips: list[bool],
    *,
    protocol: str,
    c_sample: float = 0.4,
    r_good: float = 2.0,
    r_bad: float = 2.0,
) -> dict:
    """Evaluate costly information acquisition under two explicit protocols.

    - ``always_sample``: pay ``c_sample`` every tick to observe ``x`` before acting;
      abstain (net ``-c_sample``) when ``|vote| < vote_threshold``.
    - ``confidence_gated``: abstain and pay ``c_sample`` to observe ``x`` when
      ``|vote| < vote_threshold``; when confident, skip ``c_sample``, act for
      ``+r_good`` / ``-r_bad``, and receive silent success (``x = 0``) or negative
      surprise (``x = -127 * pred``) on mismatch.
    """
    require(protocol in ("always_sample", "confidence_gated"), f"unsupported protocol {protocol!r}")
    _, genes = sa.decode_summed_genes(spec["strands"])
    vth = spec["vote_threshold"]
    h = spec["initial_state"][:]
    n = len(steps)
    energy = 0.0
    n_samples = 0
    n_acted = 0
    n_correct = 0
    n_abstain = 0

    for t, step in enumerate(steps):
        pol = step["polarity"]
        blank = bool(step["blank"])
        eff_pol = -pol if flips[t] else pol
        pred = _read_prediction(genes, h, vth)

        if protocol == "always_sample":
            n_samples += 1
            energy -= c_sample
            if pred == 0:
                n_abstain += 1
            else:
                n_acted += 1
                if pred == pol:
                    n_correct += 1
                    energy += r_good
                else:
                    energy -= r_bad
            x = 0 if blank else EVIDENCE_SCALE * eff_pol
        else:
            if pred == 0:
                n_samples += 1
                n_abstain += 1
                energy -= c_sample
                x = 0 if blank else EVIDENCE_SCALE * eff_pol
            else:
                n_acted += 1
                if pred == pol:
                    n_correct += 1
                    energy += r_good
                else:
                    energy -= r_bad
                x = 0 if (blank or pred == eff_pol) else -EVIDENCE_SCALE * pred
        h = sa.step_hidden(genes, h, x)

    return dict(
        n_ticks=n,
        net_energy=energy,
        sampling_rate=n_samples / n if n else 0.0,
        abstention_rate=n_abstain / n if n else 0.0,
        action_rate=n_acted / n if n else 0.0,
        active_accuracy=n_correct / n_acted if n_acted else 0.0,
        accuracy=n_correct / n if n else 0.0,
        profitable=(energy > 0.0),
    )


def _cp_panel(successes: int, assigned: int) -> dict:
    """Exact Clopper-Pearson bounds via yield_bounds.interval (primary panel unit)."""
    return yield_bounds.interval(successes, assigned, missing=0, endpoints=1)


def _cp_event(k: int, n: int) -> dict:
    if n <= 0:
        return dict(k=0, n=0, rate=None, ci95_low=None, ci95_high=None)
    lo, hi = sched.clopper_pearson_ci(k, n, alpha=0.05)
    return dict(k=k, n=n, rate=k / n, ci95_low=lo, ci95_high=hi)


def _summarize_standard(spec: dict, panel_rows: list[dict]) -> dict:
    n_panels = len(panel_rows)
    est_k = sum(r["est_glitch_res"] for r in panel_rows)
    est_n = sum(r["est_glitch_tot"] for r in panel_rows)
    early_k = sum(r["early_glitch_res"] for r in panel_rows)
    early_n = sum(r["early_glitch_tot"] for r in panel_rows)
    sw_k = sum(r["sw_sens"] for r in panel_rows)
    sw_n = sum(r["sw_tot"] for r in panel_rows)
    all_lats = [lat for r in panel_rows for lat in r["latencies"]]
    accs = [r["accuracy"] for r in panel_rows]
    act_accs = [r["active_accuracy"] for r in panel_rows]
    abss = [r["abstention_rate"] for r in panel_rows]

    out = dict(
        rows=spec["rows"],
        vote_threshold=spec["vote_threshold"],
        classification=CLASSIFICATION,
        status=STATUS,
        evolved_through_selection=False,
        living_benefit_demonstrated=False,
        promotion_gate=PROMOTION_GATE,
        diagnostic_reference_only=True,
        inside_evolving_population=False,
        panels=n_panels,
        accuracy_mean=_mean(accs),
        accuracy_std=_std(accs),
        active_accuracy_mean=_mean(act_accs),
        active_accuracy_std=_std(act_accs),
        abstention_rate_mean=_mean(abss),
        abstention_rate_std=_std(abss),
        panel_acc_ge_80=_cp_panel(sum(r["panel_acc_ge_80"] for r in panel_rows), n_panels),
        panel_active_acc_ge_80=_cp_panel(sum(r["panel_active_acc_ge_80"] for r in panel_rows), n_panels),
        reversal_latency_mean=_mean([float(x) for x in all_lats]) if all_lats else None,
        reversal_latency_std=_std([float(x) for x in all_lats]) if len(all_lats) >= 2 else (0.0 if all_lats else None),
        reversal_latency_max=max(all_lats) if all_lats else None,
        reversal_events_detected=len(all_lats),
        reversal_sensitivity_pooled=_cp_event(sw_k, sw_n),
        established_glitch_resistance_pooled=_cp_event(est_k, est_n),
        early_glitch_resistance_pooled=_cp_event(early_k, early_n),
    )
    if est_n > 0:
        out["panel_all_est_glitches_resisted"] = _cp_panel(
            sum(r["all_est_glitches_resisted"] for r in panel_rows), n_panels
        )
    if early_n > 0:
        out["panel_all_early_glitches_resisted"] = _cp_panel(
            sum(r["all_early_glitches_resisted"] for r in panel_rows), n_panels
        )
    if sw_n > 0:
        out["panel_all_switches_detected"] = _cp_panel(
            sum(r["all_switches_detected"] for r in panel_rows), n_panels
        )
    return out


def _summarize_costly(spec: dict, gated_rows: list[dict], always_rows: list[dict]) -> dict:
    n_panels = len(gated_rows)

    def _pack(rows: list[dict]) -> dict:
        energies = [r["net_energy"] for r in rows]
        s_rates = [r["sampling_rate"] for r in rows]
        abss = [r["abstention_rate"] for r in rows]
        act_accs = [r["active_accuracy"] for r in rows]
        return dict(
            net_energy_mean=_mean(energies),
            net_energy_std=_std(energies),
            sampling_rate_mean=_mean(s_rates),
            abstention_rate_mean=_mean(abss),
            active_accuracy_mean=_mean(act_accs),
            panel_profitable=_cp_panel(sum(r["profitable"] for r in rows), n_panels),
        )

    return dict(
        rows=spec["rows"],
        vote_threshold=spec["vote_threshold"],
        classification=CLASSIFICATION,
        status=STATUS,
        evolved_through_selection=False,
        living_benefit_demonstrated=False,
        promotion_gate=PROMOTION_GATE,
        diagnostic_reference_only=True,
        inside_evolving_population=False,
        panels=n_panels,
        confidence_gated=_pack(gated_rows),
        always_sample=_pack(always_rows),
    )


def evaluate_all_regimes(
    primary: dict[str, dict],
    variants: dict[str, dict],
    *,
    panels: int = DEFAULT_PANELS,
    total_ticks: int = 120,
    base_seed: int = 20261229,
) -> dict:
    """Evaluate all 5 decoupled V2 regimes across >=100 independent held-out panels."""
    integer(panels, 100, 2000)
    integer(total_ticks, 60, 1024)

    leakage_audits: dict[str, dict] = {}
    regime_panels: dict[str, list[tuple[dict, list[bool], tuple[int, ...]]]] = {}
    for regime in REGIMES:
        plist = [_generate_regime_panel(regime, i, total_ticks, base_seed) for i in range(panels)]
        regime_panels[regime] = plist
        audit = sched.audit_leakage([p[0] for p in plist])
        require(audit["passed"], f"V2 leakage audit failed for regime {regime!r}: {audit['leaked_pairs']}")
        leakage_audits[regime] = dict(
            passed=audit["passed"],
            n_schedules=audit["n_schedules"],
            n_samples=audit["n_samples"],
            leaked_pairs=audit["leaked_pairs"],
            prev_blank_to_switched_r=audit["pairs"]["prev_blank->switched"]["pearson_r"],
            blank_parity_to_polarity_r=audit["pairs"]["blank_parity->polarity"]["pearson_r"],
        )

    def _run_set(specs: dict[str, dict]) -> dict:
        out: dict[str, dict] = {}
        for regime in REGIMES:
            plist = regime_panels[regime]
            by_strat: dict[str, dict] = {}
            for name, spec in specs.items():
                if regime == "costly_information":
                    gated = [
                        _evaluate_costly_panel(spec, sc["steps"], flips, protocol="confidence_gated")
                        for sc, flips, _ in plist
                    ]
                    always = [
                        _evaluate_costly_panel(spec, sc["steps"], flips, protocol="always_sample")
                        for sc, flips, _ in plist
                    ]
                    by_strat[name] = _summarize_costly(spec, gated, always)
                else:
                    rows = [
                        _evaluate_standard_panel(spec, sc["steps"], flips, gt)
                        for sc, flips, gt in plist
                    ]
                    by_strat[name] = _summarize_standard(spec, rows)
            out[regime] = by_strat
        return out

    # Explicit c_sample sweep on costly_information for the 4 primary families.
    cost_sweep: dict[str, dict[str, dict]] = {}
    cost_plist = regime_panels["costly_information"]
    for c_val in COST_SWEEP:
        key = f"{c_val:.1f}"
        cost_sweep[key] = {}
        for name, spec in primary.items():
            gated_e = [
                _evaluate_costly_panel(spec, sc["steps"], flips, protocol="confidence_gated", c_sample=c_val)["net_energy"]
                for sc, flips, _ in cost_plist
            ]
            always_e = [
                _evaluate_costly_panel(spec, sc["steps"], flips, protocol="always_sample", c_sample=c_val)["net_energy"]
                for sc, flips, _ in cost_plist
            ]
            cost_sweep[key][name] = dict(
                gated_net_energy_mean=_mean(gated_e),
                always_sample_net_energy_mean=_mean(always_e),
            )

    # Explicit 2-consecutive-glitch probe (shows hysteresis abstains safely instead of flipping).
    double_glitch_probe: dict[str, dict] = {}
    probe_seq = [EVIDENCE_SCALE] * 8 + [-EVIDENCE_SCALE, -EVIDENCE_SCALE] + [EVIDENCE_SCALE] * 4
    for name, spec in {**primary, **variants}.items():
        _, genes = sa.decode_summed_genes(spec["strands"])
        h = spec["initial_state"][:]
        preds = []
        for x in probe_seq:
            h = sa.step_hidden(genes, h, x)
            preds.append(_read_prediction(genes, h, spec["vote_threshold"]))
        double_glitch_probe[name] = dict(
            after_1_glitch=preds[8],
            after_2_glitches=preds[9],
            after_recovery=preds[11],
            resisted_1_glitch=(preds[8] == 1),
            abstained_on_2_glitches=(preds[9] == 0),
            flipped_wrong_on_2_glitches=(preds[9] == -1),
        )

    return dict(
        panels=panels,
        total_ticks=total_ticks,
        leakage_audits=leakage_audits,
        primary=_run_set(primary),
        algebraic_variants=_run_set(variants),
        cost_sweep=cost_sweep,
        double_glitch_probe=double_glitch_probe,
    )


# ---------------------------------------------------------------------------
# Exact algebraic proofs & mutational accessibility analysis
# ---------------------------------------------------------------------------

def _analyze_edit_neighborhood(spec: dict) -> dict:
    """Classify all single-edit allele perturbations around a diagnostic reference circuit."""
    strands = spec["strands"]
    rows = spec["rows"]
    width = sa.OFFSETS[rows]
    vth = spec["vote_threshold"]

    def _signature(st: list[list[int]]) -> dict:
        _, genes = sa.decode_summed_genes(st)
        # Deterministic 4-property probe: consistent (+1x8), early glitch (+1,-1,+1),
        # established glitch (+1x8,-1,+1), sustained reversal (+1x8,-1x10).
        def run(seq: list[int]) -> list[int]:
            h = spec["initial_state"][:]
            out = []
            for x in seq:
                h = sa.step_hidden(genes, h, x)
                out.append(_read_prediction(genes, h, vth))
            return out

        cons = run([EVIDENCE_SCALE] * 8)
        early = run([EVIDENCE_SCALE, -EVIDENCE_SCALE, EVIDENCE_SCALE])
        est = run([EVIDENCE_SCALE] * 8 + [-EVIDENCE_SCALE, EVIDENCE_SCALE])
        rev = run([EVIDENCE_SCALE] * 8 + [-EVIDENCE_SCALE] * 10)
        lat = next((i - 7 for i in range(8, len(rev)) if rev[i] == -1), None)
        return dict(
            consistent_ok=all(p == 1 for p in cons),
            blank_persists=(run([EVIDENCE_SCALE] * 8 + [0] * 6)[-1] == 1),
            early_glitch_resisted=(early[1] == 1),
            est_glitch_resisted=(est[8] == 1),
            reverses=(lat is not None),
            rev_latency=lat,
            tuple_score=(
                int(all(p == 1 for p in cons))
                + int(est[8] == 1)
                + int(early[1] == 1)
                + int(lat is not None and lat <= 6)
            ),
        )

    base = _signature(strands)
    counts = Counter()
    for side in (0, 1):
        for site in range(width):
            for delta in (-1, 1):
                new_val = sa.clip_allele(strands[side][site] + delta)
                if new_val == strands[side][site]:
                    counts["clamped"] += 1
                    continue
                mutated = [strands[0][:], strands[1][:]]
                mutated[side][site] = new_val
                sig = _signature(mutated)
                if sig == base:
                    counts["neutral_exact"] += 1
                elif not base["est_glitch_resisted"] and sig["consistent_ok"] and sig["est_glitch_resisted"] and sig["reverses"]:
                    counts["gains_glitch_resistance_slower_reversal"] += 1
                elif sig["consistent_ok"] and sig["est_glitch_resisted"] and sig["reverses"]:
                    counts["preserves_hysteresis"] += 1
                elif sig["tuple_score"] > base["tuple_score"]:
                    counts["improving"] += 1
                else:
                    counts["deleterious"] += 1

    total = sum(counts.values())
    require(total == 2 * 2 * width, "single-edit proposal count mismatch")
    preserving = (
        counts["neutral_exact"]
        + counts["preserves_hysteresis"]
        + counts["gains_glitch_resistance_slower_reversal"]
    )
    return dict(
        rows=rows,
        diploid_loci=2 * width,
        expressed_loci_per_strand=sa.expressed_locus_count(rows),
        total_single_edit_proposals=total,
        base_properties=base,
        counts=dict(sorted(counts.items())),
        non_deleterious_rate=preserving / total,
        strict_exact_robustness=counts["neutral_exact"] / total,
    )


def _pad_strand(strand: list[int], target_rows: int) -> list[int]:
    width = sa.OFFSETS[target_rows]
    require(len(strand) <= width, "cannot shrink strand")
    return strand + [0] * (width - len(strand))


def _l1_distance(a: dict, b: dict) -> int:
    rows = max(a["rows"], b["rows"])
    sa0 = _pad_strand(a["strands"][0], rows)
    sb0 = _pad_strand(b["strands"][0], rows)
    sa1 = _pad_strand(a["strands"][1], rows)
    sb1 = _pad_strand(b["strands"][1], rows)
    return sum(abs(x - y) for x, y in zip(sa0, sb0, strict=True)) + sum(
        abs(x - y) for x, y in zip(sa1, sb1, strict=True)
    )


def _verify_autonomous_period_theorem() -> dict:
    """Verify exact eigenvalue/period bound for 1-row and 2-row lower-triangular W32 circuits.

    Every lower-triangular matrix over ``{-1, 0, +1}`` has real diagonal eigenvalues in
    ``{-1, 0, +1}``, so an unforced autonomous circuit starting from any nonzero state
    converges to a fixed point or a period-2 sign cycle (never a longer blind timer).
    """
    seen_periods = Counter()
    max_period = 0
    for l00, l10, l11 in product((-1, 0, 1), repeat=3):
        strands = _make_strands(2, ((_loop_idx(0, 0), l00), (_loop_idx(1, 0), l10), (_loop_idx(1, 1), l11)))
        _, genes = sa.decode_summed_genes(strands)
        h = [EVIDENCE_SCALE, 0]
        trace: list[tuple[int, int]] = []
        idx_map: dict[tuple[int, int], int] = {}
        period = 0
        for step in range(40):
            key = (h[0], h[1])
            if key in idx_map:
                period = step - idx_map[key]
                break
            idx_map[key] = step
            trace.append(key)
            h = sa.step_hidden(genes, h, 0)
        require(period in (1, 2), f"unexpected autonomous period {period} for {(l00, l10, l11)}")
        seen_periods[str(period)] += 1
        max_period = max(max_period, period)
    return dict(
        matrices_checked=27,
        period_counts=dict(sorted(seen_periods.items())),
        max_autonomous_period=max_period,
        theorem_verified=(max_period <= 2),
    )


def _verify_saturation_and_readout_theorems(primary: dict[str, dict], variants: dict[str, dict]) -> dict:
    """Verify exact saturation latency, 1-glitch cancellation, and vote-level cardinality."""
    def _latency_from_sat(spec: dict) -> int:
        _, genes = sa.decode_summed_genes(spec["strands"])
        h = spec["initial_state"][:]
        for _ in range(30):
            h = sa.step_hidden(genes, h, EVIDENCE_SCALE)
        for t in range(1, 30):
            h = sa.step_hidden(genes, h, -EVIDENCE_SCALE)
            if _read_prediction(genes, h, spec["vote_threshold"]) == -1:
                return t
        return -1

    def _max_state_abs(spec: dict) -> int:
        _, genes = sa.decode_summed_genes(spec["strands"])
        h = spec["initial_state"][:]
        peak = 0
        for _ in range(30):
            h = sa.step_hidden(genes, h, EVIDENCE_SCALE)
            peak = max(peak, *(abs(v) for v in h))
        return peak

    def _vote_levels(spec: dict) -> int:
        _, genes = sa.decode_summed_genes(spec["strands"])
        levels = set()
        for signs in product((-1, 0, 1), repeat=spec["rows"]):
            levels.add(sa.motor_offsets(genes, list(signs))[sa.GATHER] // sa.GAIN)
        return len(levels)

    def _blank_reset_ticks(spec: dict) -> int | None:
        _, genes = sa.decode_summed_genes(spec["strands"])
        h = spec["initial_state"][:]
        for _ in range(20):
            h = sa.step_hidden(genes, h, EVIDENCE_SCALE)
        for t in range(1, 40):
            h = sa.step_hidden(genes, h, 0)
            if _read_prediction(genes, h, spec["vote_threshold"]) == 0:
                return t
        return None

    checked = {}
    for name, spec in {**primary, **variants}.items():
        if name == "timer":
            continue
        checked[name] = dict(
            rows=spec["rows"],
            peak_state_abs=_max_state_abs(spec),
            saturates_at_1023=(_max_state_abs(spec) == sa.STATE_CLIP),
            reversal_latency_from_saturation=_latency_from_sat(spec),
            distinct_linear_vote_levels=_vote_levels(spec),
            blank_ticks_until_abstention=_blank_reset_ticks(spec),
        )
    # Exact algebraic check: fixed_counter saturates at 1023 (latency 9),
    # hyst2_iir saturates at 1023 with 2x step (latency 6),
    # hysteresis (hyst6_35) stays strictly below 1023 (|r4|<=381, |r5|<=635, latency 3).
    require(checked["last_outcome"]["reversal_latency_from_saturation"] == 1, "last_outcome latency != 1")
    require(checked["fixed_counter"]["reversal_latency_from_saturation"] == 9, "fixed_counter latency != 9")
    require(checked["hyst2_iir"]["reversal_latency_from_saturation"] == 6, "hyst2_iir latency != 6")
    require(checked["hysteresis"]["reversal_latency_from_saturation"] == 3, "hysteresis latency != 3")
    require(checked["hysteresis"]["distinct_linear_vote_levels"] == 5, "hysteresis vote levels != 5")
    require(checked["last_outcome"]["distinct_linear_vote_levels"] == 3, "last_outcome vote levels != 3")
    require(not checked["hysteresis"]["saturates_at_1023"], "hyst6_35 should not saturate at 1023")
    return checked


def analyze_algebra_and_accessibility(primary: dict[str, dict], variants: dict[str, dict]) -> dict:
    """Exact algebraic conditions, distances, and single-edit mutational accessibility."""
    all_specs = {
        "last_outcome": primary["last_outcome"],
        "fixed_counter": primary["fixed_counter"],
        "hyst2_iir": variants["hyst2_iir"],
        "hysteresis": primary["hysteresis"],
    }
    distances_from_zero = {k: v["nonzero_alleles"] for k, v in all_specs.items()}
    pairwise_l1 = {
        f"{a}->{b}": _l1_distance(all_specs[a], all_specs[b])
        for a in all_specs
        for b in all_specs
        if a != b
    }
    neighborhoods = {name: _analyze_edit_neighborhood(spec) for name, spec in all_specs.items()}

    # Opportunity scaling strictly inside <=6 rows (matching Wave 1 sixrow_accessibility.py).
    per_birth_rate = 0.125
    per_expressed_locus_rate = per_birth_rate / sa.expressed_locus_count(MAX_ROWS)
    discovery_scaling = {}
    for name, spec in all_specs.items():
        k = spec["nonzero_alleles"]
        expr = sa.expressed_locus_count(spec["rows"])
        p_birth = per_birth_rate * (k / expr)
        p_locus = 1.0 - (1.0 - per_expressed_locus_rate) ** k
        # Probability of simultaneous exact-sign hit (rough lower-order benchmark: (1/6)^k times target selection).
        discovery_scaling[name] = dict(
            rows=spec["rows"],
            nonzero_alleles=k,
            expressed_loci_per_strand=expr,
            diploid_loci=2 * sa.total_locus_count(spec["rows"]),
            per_birth_single_hit_target_prob=p_birth,
            per_expressed_locus_any_target_hit_prob=p_locus,
            joint_exact_sign_product_from_zero=(1.0 / (2.0 * expr)) ** k,
        )

    # Exact bridge check: last_outcome (row 0) -> fixed_counter (row 0) is 1 edit (l00: 0->+1).
    # Verify exact row-0 -> row-1 embedding distance to hyst2_iir:
    # keeping r0=(s0=+1, m0=+1) and adding r1=(s1=+1, l10=+1, l11=+1, m1=+2) gives 5 edits
    # from last_outcome and resists glitches without breaking single-edit continuity.
    hyst2_over_lo = _make_strands(
        2,
        (
            (_sense_idx(0), 1), (_gather_idx(0), 1),
            (_sense_idx(1), 1), (_loop_idx(1, 0), 1), (_loop_idx(1, 1), 1), (_gather_idx(1), 2),
        ),
    )
    _, g_bridge = sa.decode_summed_genes(hyst2_over_lo)
    h = [0, 0]
    bridge_ok = True
    for x in [EVIDENCE_SCALE, -EVIDENCE_SCALE, EVIDENCE_SCALE]:
        h = sa.step_hidden(g_bridge, h, x)
        if _read_prediction(g_bridge, h, 1) != 1:
            bridge_ok = False
    require(bridge_ok, "hyst2_over_last_outcome bridge failed early-glitch check")

    return dict(
        autonomous_period_theorem=_verify_autonomous_period_theorem(),
        saturation_and_readout_theorems=_verify_saturation_and_readout_theorems(primary, variants),
        edits_from_zero=distances_from_zero,
        pairwise_l1_distances=pairwise_l1,
        single_edit_neighborhoods=neighborhoods,
        discovery_scaling=discovery_scaling,
        last_outcome_to_hyst2_bridge=dict(
            edits_from_last_outcome=5,
            extra_rows=1,
            motor_dominance_ratio="m1=+2 > m0=+1",
            resists_early_t1_glitch=bridge_ok,
        ),
        silent_success_corollary=(
            "Under confidence_gated costly acquisition, silent success feeds x=0 so fixed_counter "
            "stops ramping toward +-1023; it hovers near minimal +-127 and flips in 1-2 negative-surprise "
            "ticks, reversing its always_sample saturation penalty."
        ),
    )


def build(
    *,
    panels: int = DEFAULT_PANELS,
    total_ticks: int = 120,
    base_seed: int = 20261229,
) -> dict:
    """Run the complete <=6-row diagnostic confidence and generalization study."""
    t0 = time.perf_counter()
    integer(panels, 100, 2000)
    integer(total_ticks, 60, 1024)
    primary, variants = build_reference_circuits()
    evaluations = evaluate_all_regimes(
        primary,
        variants,
        panels=panels,
        total_ticks=total_ticks,
        base_seed=base_seed,
    )
    algebra = analyze_algebra_and_accessibility(primary, variants)

    # Hard safety invariant check on every circuit object.
    for spec in (*primary.values(), *variants.values()):
        require(1 <= spec["rows"] <= MAX_ROWS, "row limit violated")
        require(spec["zero_hidden_layers"] is True, "hidden layers forbidden")
        require(spec["zero_external_tables"] is True, "external tables forbidden")
        require(spec["classification"] == CLASSIFICATION, "must stay diagnostic_only")
        require(spec["status"] == STATUS, "must stay diagnostic")
        require(spec["evolved_through_selection"] is False, "must not claim evolved_through_selection")
        require(spec["living_benefit_demonstrated"] is False, "must not claim living_benefit_demonstrated")
        require(spec["promotion_gate"] == PROMOTION_GATE, "missing promotion_gate")
        require(spec["diagnostic_reference_only"] is True, "must stay diagnostic_reference_only")
        require(spec["inside_evolving_population"] is False, "must stay outside evolving population")
        require(spec["execution_authority"] is False, "execution_authority must be False")

    scientific_body = dict(
        schema=SCHEMA,
        classification=CLASSIFICATION,
        status=STATUS,
        evolved_through_selection=False,
        living_benefit_demonstrated=False,
        promotion_gate=PROMOTION_GATE,
        max_rows=MAX_ROWS,
        zero_hidden_layers=True,
        zero_external_tables=True,
        diagnostic_reference_only=True,
        inside_evolving_population=False,
        execution_authority=False,
        input_mode="external_signed_evidence",
        externally_supplied_computation=True,
        external_computation="x = 127 * cue * obs_fb",
        config=dict(
            panels=panels,
            total_ticks=total_ticks,
            base_seed=base_seed,
            glitch_ticks=list(GLITCH_TICKS),
            cost_sweep=list(COST_SWEEP),
            costly_payoffs=dict(r_good=2.0, r_bad=2.0, default_c_sample=0.4),
        ),
        primary_circuits=primary,
        variant_circuits=variants,
        evaluations=evaluations,
        algebra_and_accessibility=algebra,
    )
    sci_hash = digest(scientific_body)
    exec_meta = dict(
        elapsed_seconds=time.perf_counter() - t0,
        timing_excluded_from_scientific_sha256=True,
    )
    body = dict(
        **scientific_body,
        scientific_sha256=sci_hash,
        sha256=sci_hash,
        execution_metadata=exec_meta,
        execution_metadata_sha256=digest(exec_meta),
    )
    return body


if __name__ == "__main__":
    print(json.dumps(build(), indent=2, sort_keys=True))
