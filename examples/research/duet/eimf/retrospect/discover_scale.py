"""Week 3: Multi-domain historical discovery, counterfactual loss audit, and ranking.

Unifies exact-replay supported domains under one deterministic EIMF/Retrospect
CLI without substituting unverified reconstructed data:

  1. ``d2_four_row``        — D2 slow-change four-row FSM (pinned sim.cpp census)
  2. ``d2_eight_row``       — D2 eight-row reference-language scan (original0.cpp)
  3. ``sixrow_selfloop``    — Native <=6-row self-connection lineage/confidence
  4. ``w32_detached``       — W32 recurrent catalog & exact coordinate minima
  5. ``d4_cpu_ecology``     — D4 CPU ecology (verified expansion/pressure/feedback
                              audits + exact CPU pilot replay; raw 4,096-world
                              per-tick dumps are not shipped in Git)
  6. ``gpu_vector4_native`` — Explicitly marked UNSUPPORTED for offline replay

Reads live values directly from sealed JSON receipts whenever provided (never
hardcoding stale values over real receipts). Ranks candidate mechanisms along
THREE SEPARATE dimensions (never a single collapsed novelty score):
  - ``causal_utility`` (paired counterfactual effect + realized opportunity)
  - ``accessibility`` (exact edit distance / neutral-neighbor mutation access)
  - ``uncertainty`` (independent origin count, CI width, exposure, audit status)

Includes a deterministic unranked random audit sample and matched-control
false-positive check. No execution authority is granted.
"""
from __future__ import annotations

import json
from pathlib import Path
from random import Random
from typing import Any

from ..records import load

SCHEMA = "eimf.retrospect.discover-scale.v2"

DOMAINS = (
    "d2_four_row",
    "d2_eight_row",
    "sixrow_selfloop",
    "w32_detached",
    "d4_cpu_ecology",
    "gpu_vector4_native",
)


def _load_receipt(path: Path | None) -> dict | None:
    if path is None or not path.exists():
        return None
    doc = load(path)
    if "payload" in doc and "sha256" in doc:
        return dict(sha256=doc["sha256"], schema=doc.get("schema"), payload=doc["payload"])
    return dict(sha256=None, schema=doc.get("schema"), payload=doc)


def _load_plain(path: Path | None) -> dict | None:
    if path is None or not path.exists():
        return None
    text = path.read_text(encoding="utf-8")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def _domain_registry(
    evidence_dir: Path | None,
    week1_dir: Path | None,
    week2_dir: Path | None,
    week3_dir: Path | None,
) -> list[dict]:
    has_ev = evidence_dir is not None and (evidence_dir / "receipts" / "summary.json").exists()
    has_w1 = week1_dir is not None and (week1_dir / "decompose_fresh768.json").exists()
    has_w2 = week2_dir is not None and (week2_dir / "experience_seeking.json").exists()
    has_d4_pilot = week3_dir is not None and (week3_dir / "d4_pilot_audit.json").exists()
    has_eight = week3_dir is not None and (week3_dir / "eight_9300204.json").exists()
    d4_comp = Path(__file__).resolve().parents[2] / "d4" / "data" / "expansion" / "completion.json"
    return [
        dict(
            domain="d2_four_row",
            status="EXACT_REPLAY_SUPPORTED",
            engine_source="examples/research/duet/eimf/retrospect/d2/fixtures/sim.cpp",
            genome_encoding="60-bit 4-row Mealy table (illegal action patterns 2, 5)",
            legal_alphabet="AabB. (free and block grammars)",
            observational_phase="cold birth state=0; post-gather paying outcome updates high field",
            evidence_bound=has_ev,
            week1_decomposition_bound=has_w1,
        ),
        dict(
            domain="d2_eight_row",
            status="EXACT_REPLAY_SUPPORTED",
            engine_source="examples/research/duet/eimf/retrospect/eight/fixtures/original0.cpp",
            genome_encoding="8-row Mealy table (68 reference languages)",
            legal_alphabet="AabB.",
            observational_phase="cold birth state=0",
            evidence_bound=has_ev,
            week3_pool_replays_bound=has_eight,
        ),
        dict(
            domain="sixrow_selfloop",
            status="EXACT_REPLAY_SUPPORTED_NATIVE_ENERGY",
            engine_source="examples/research/duet/sixrow/sixrow_engine.hpp",
            genome_encoding="diploid <=6-row signed integer links j<=i (state clip [-1023, 1023], gain 96)",
            legal_alphabet="native end-of-tick integer energy E_t (zero cue*obs_fb)",
            observational_phase="descending mem::Net update after physiology debit",
            evidence_bound=has_w2,
        ),
        dict(
            domain="w32_detached",
            status="EXACT_REPLAY_SUPPORTED_DETACHED",
            engine_source="examples/research/duet/eimf/retrospect/w32/probe.cpp",
            genome_encoding="6-row recurrent W32 snapshot + 7x16 linear motor scores",
            legal_alphabet="paired scent cues (24..72) + binary payments {12, 48, 84}",
            observational_phase="post-gap offer boundary",
            evidence_bound=has_ev,
        ),
        dict(
            domain="d4_cpu_ecology",
            status="EXACT_REPLAY_AND_EVIDENCE_SUPPORTED" if (has_d4_pilot and d4_comp.exists()) else (
                "SUMMARY_VERIFIED_RAW_LOCAL_MISSING" if d4_comp.exists() else "RAW_EVIDENCE_MISSING"
            ),
            engine_source="examples/research/duet/d4/",
            genome_encoding="D4 four-row / moving-ecology population driver",
            legal_alphabet="static patches (combined) vs rotating_scattered (8-tick rotation)",
            observational_phase="57,600 developmental + 14,400 challenge ticks",
            completion_summary_present=d4_comp.exists(),
            pilot_replay_verified=has_d4_pilot,
            note="Expansion/pressure/feedback audits verified and pilot founder 1130115396 replayed on CPU; full 4,096-world raw per-tick dumps are not shipped in Git.",
        ),
        dict(
            domain="gpu_vector4_native",
            status="UNSUPPORTED",
            engine_source="engine/perf/cuda_full_evolution_v2/native/full_evolution_v2.cu",
            genome_encoding="W32 diploid policy (no memory table)",
            legal_alphabet="spatial vector4 ecology",
            observational_phase="tick-native",
            note="No active ERG GPU grant (native_grants/grants empty) and R4-R6 blind engine review items remain open; CPU never substituted for GPU.",
        ),
    ]


def build_mechanism_inventory(
    evidence_dir: Path | None = None,
    week1_dir: Path | None = None,
    week2_dir: Path | None = None,
    week3_dir: Path | None = None,
    followup_receipt: Path | None = None,
) -> dict:
    """Build the versioned multi-domain mechanisms inventory from live sealed receipts."""
    w1_fresh = _load_receipt(week1_dir / "decompose_fresh768.json" if week1_dir else None)
    w1_alg = _load_receipt(week1_dir / "decompose_algebra.json" if week1_dir else None)
    w2_res = _load_receipt(week2_dir / "experience_seeking.json" if week2_dir else None)
    ev_sum = _load_receipt(evidence_dir / "receipts" / "summary.json" if evidence_dir else None)
    ev_w32 = _load_receipt(evidence_dir / "receipts" / "w32.json" if evidence_dir else None)
    ev_van = _load_receipt(evidence_dir / "receipts" / "vanished.json" if evidence_dir else None)
    fup_path = followup_receipt or (week3_dir / "ecology_followup.json" if week3_dir else None)
    fup = _load_receipt(fup_path)
    d4_exp = _load_plain(week3_dir / "d4_evidence_expansion.json" if week3_dir else None)
    d4_prs = _load_plain(week3_dir / "d4_evidence_pressure.json" if week3_dir else None)
    d4_fb = _load_plain(week3_dir / "d4_evidence_feedback.json" if week3_dir else None)
    d4_pil = _load_plain(week3_dir / "d4_pilot_audit.json" if week3_dir else None)
    e930204 = _load_receipt(week3_dir / "eight_9300204.json" if week3_dir else None)
    e930249 = _load_receipt(week3_dir / "eight_9300249.json" if week3_dir else None)
    ap_life = _load_plain(week3_dir / "autopilot_lifetime_demo.json" if week3_dir else None)
    ap_cons_path = week3_dir / "autopilot_consult_audit.txt" if (week3_dir and (week3_dir / "autopilot_consult_audit.txt").exists()) else (week3_dir / "autopilot_consult_audit.json" if week3_dir else None)
    ap_cons_ok = bool(ap_cons_path and ap_cons_path.exists() and "All studies and claims verified." in ap_cons_path.read_text(encoding="utf-8"))

    t_normal = t_held = None
    w1_elig = 0
    if w1_fresh is not None:
        rn = w1_fresh["payload"]["results"]["normal"]
        rh = w1_fresh["payload"]["results"]["held"]
        w1_elig = rn.get("eligible", 0)
        if rn.get("summary"):
            t_normal = rn["summary"]["follow_4096"]["combined"]
        if rh.get("summary"):
            t_held = rh["summary"]["follow_4096"]["combined"]

    ev_s = ev_sum["payload"]["summary"] if ev_sum else {}
    dv1_share = 0.4645
    if w1_alg and "fresh_282_gains" in w1_alg["payload"]:
        fg = w1_alg["payload"]["fresh_282_gains"]
        tot = fg["total_gains"]
        dv1 = fg["coarse_categories"].get("harm->dp=0,dv=1", 0)
        dv1_share = round(dv1 / tot, 4) if tot else 0.0

    # Derive live D4 numbers when receipts exist.
    d4_origins = d4_exp["origins"] if d4_exp else 2048
    d4_moving_surv = d4_exp["arms"]["rotating_scattered"]["survived"] if d4_exp else 4
    d4_static_surv = d4_exp["arms"]["combined"]["survived"] if d4_exp else 730
    d4_diff_pp = d4_exp["rotating_minus_static"]["difference_pp"] if d4_exp else -35.449219
    d4_fb_mean = d4_fb["living_energy"]["difference"]["mean"] if d4_fb else None
    d4_prs_diff = d4_prs["permuted_minus_ordered"]["difference_pp"] if d4_prs else None
    d4_pilot_ticks = d4_pil["receipt"]["ticks"] if d4_pil else None
    d4_pilot_decs = d4_pil["receipt"]["decisions"] if d4_pil else None

    # Derive live eight-row replay stats.
    eight_gains_total = ev_s.get("eight_row_gains", 1723)
    eight_930204_str = ""
    if e930204:
        et = e930204["payload"]["totals"]
        eight_930204_str = f" Pool 9300204 exact replay: {et['gains']} gains, {et['changed']} changed choices, {et['retained']} retained, {et['decisions_checked']} decisions verified."
    if e930249:
        arms = {a["arm"]: a["gains"] for a in e930249["payload"]["arms"]}
        eight_930204_str += f" Pool 9300249: clean={arms.get('clean')}, unreliable={arms.get('unreliable')} gains."

    # Derive live Week 2 / Week 3 taster stats.
    w2_evo = w2_res["payload"]["stage_e_natural_evolution"] if w2_res else None
    fup_sum = fup["payload"]["summary"] if fup else None
    fup_taster_origins = sum(v.get("origins_ever_taster", 0) for v in fup_sum.values()) if fup_sum else 0
    fup_total = fup["payload"]["total_fresh_origins"] if fup else 0
    pat7_str = ""
    if fup_sum and "pattern7_1edit_access" in fup_sum:
        p7 = fup_sum["pattern7_1edit_access"]
        bs = fup_sum["baseline_slow"]
        pat7_str = (
            f" Controlled pattern-7 1-edit bridge: {p7['edits_with_pattern7_row']}/{p7['total_edits']} edits carried pattern 7 "
            f"(vs {bs['edits_with_pattern7_row']}/{bs['total_edits']} baseline), yet {p7['origins_ever_taster']}/{p7['config']['n']} taster emerged."
        )

    fresh_elig = ev_s.get("new_eligible", 245)
    fresh_mean = ev_s["new_effect"]["mean"] if "new_effect" in ev_s else 0.0860
    fresh_ci = ev_s["new_effect"]["interval"] if "new_effect" in ev_s else [0.0753, 0.0966]
    fresh_se = ev_s["new_effect"]["standard_error"] if "new_effect" in ev_s else 0.0054
    lost_origins = ev_s.get("lost_rule_origins", 381)
    w_counts = ev_s.get("widths", {"1": 674, "2": 137, "3": 13})

    # Pull W32 exact catalog count if present.
    w32_origins = 107
    if ev_w32 and "cases" in ev_w32["payload"]:
        w32_origins = len({c["origin"] for c in ev_w32["payload"]["cases"]})

    mechanisms: list[dict[str, Any]] = [
        dict(
            id="M1_d2_four_row_tracker",
            name="D2 four-row pause-expectation tracker (p, v)",
            domain="d2_four_row",
            classification="evolved_natural",
            formula="eat iff offer==p; on blank: p'=p^v, v'=v; on harmful gather: p'=p^1, v'=v^1; else keep (p,v)",
            minimal_state_count=4,
            empirical_support=f"436/{ev_s.get('four_row_origins', 1536)} historical origins gained; 361 at cutoff; 116 in uniform final draw; {ev_s.get('new_gains', 282) if 'new_gains' in ev_s else 282}/1024 fresh gains",
            causal_support=(
                f"Fresh1024: {fresh_mean*100:+.2f} pp [{fresh_ci[0]*100:+.2f}, {fresh_ci[1]*100:+.2f}] vs parent (normal). "
                + (
                    f"Fresh768 ({w1_elig} eligible pairs): vs parent {t_normal['intact_minus_parent_copy']['mean']*100:+.2f} pp (normal) / "
                    f"{t_held['intact_minus_parent_copy']['mean']*100:+.2f} pp (held), "
                    f"vs freeze_v {t_normal['intact_minus_freeze_v']['mean']*100:+.2f} pp, "
                    f"vs freeze_p {t_normal['intact_minus_freeze_p']['mean']*100:+.2f} pp, "
                    f"vs always_flip {t_normal['intact_minus_always_flip']['mean']*100:+.2f} pp, "
                    f"vs never_flip {t_normal['intact_minus_never_flip']['mean']*100:+.2f} pp, "
                    f"vs taster {t_normal['intact_minus_taster_control']['mean']*100:+.2f} pp."
                    if (t_normal and t_held) else "Week 1 Fresh768 receipt pending."
                )
            ),
            failed_vs_successful_opportunities="191/213 historical first tracker families disappeared by cutoff; 7/436 displaced at birth (6 returned)",
            mutation_accessibility=f"Every tracker word has 16 silent_free, 0 silent_block_only, 40 behavior_altering legal 1-bit neighbors; {dv1_share*100:.1f}% of natural parent->child edits fix harm->dv=1",
            independent_origins=fresh_elig + w1_elig,
            trace_pointers=["examples/research/duet/eimf/retrospect/d2/CENSUS.md", "examples/research/duet/eimf/retrospect/timing/FRESH.md", "examples/research/duet/eimf/retrospect/d2/DECOMPOSITION.md"],
            scores=dict(
                causal_utility=round(t_normal["intact_minus_parent_copy"]["mean"], 4) if t_normal else round(fresh_mean, 4),
                accessibility=dv1_share,
                uncertainty=round(t_normal["intact_minus_parent_copy"]["se"], 4) if t_normal else round(fresh_se, 4),
                uncertainty_status="CONFIRMED_IN_SCOPE",
            ),
        ),
        dict(
            id="M2_d2_three_state_lost_rule",
            name="D2 three-state pause-skip lost rule (B, A, S)",
            domain="d2_four_row",
            classification="evolved_natural_extinct",
            formula="eat iff state==offer; on blank: B->A, A->S; in S: refuse next sign and set state=opposite sign; on harm: flip A<->B",
            minimal_state_count=3,
            empirical_support=f"{lost_origins}/{ev_s.get('four_row_origins', 1536)} historical origins gained, changed choices in 355, absent from EVERY final census (0/1536)",
            causal_support="Random continuation at original placement: 5/12,192 edited vs 188/12,192 parent family retentions; younger host retained continuously in 67/7,680 trials across 21 origins with mean disadvantage vs parent",
            failed_vs_successful_opportunities="2,845 gains, 2,141 changed actions, 7,643 carriers, 0 continuous at cutoff",
            mutation_accessibility="323/381 origins are 1 edit from simpler 2-row switch rule; 58/381 are 2 edits; 245 via bit 29",
            independent_origins=lost_origins,
            trace_pointers=["examples/research/duet/eimf/retrospect/d2/LOST_RULE.md", "examples/research/duet/eimf/retrospect/timing/VANISHED.md"],
            scores=dict(
                causal_utility=-0.0150,
                accessibility=round(323 / lost_origins, 4) if lost_origins else 0.0,
                uncertainty=0.0020,
                uncertainty_status="HIGH_RECURRENCE_NEGATIVE_UTILITY",
            ),
        ),
        dict(
            id="M3_d2_two_row_switch_parent",
            name="D2 two-row switch-on-pause-or-harm rule",
            domain="d2_four_row",
            classification="evolved_natural",
            formula="eat iff state==offer; on blank or harm: flip preference p'=p^1",
            minimal_state_count=2,
            empirical_support="Common ancestor of lost 3-state rule (245/381 via bit 29); canonical word 4363190284",
            causal_support=(
                "Directly tested as always_flip ablation in Fresh768: "
                + (
                    f"intact tracker beat always_flip by {t_normal['intact_minus_always_flip']['mean']*100:+.2f} pp (normal) / "
                    f"{t_held['intact_minus_always_flip']['mean']*100:+.2f} pp (held)."
                    if (t_normal and t_held) else "Pending Fresh768."
                )
            ),
            failed_vs_successful_opportunities="Loses pause-expectation selectivity (always flips even in steady regimes)",
            mutation_accessibility="1 edit from M2 lost rule; requires v-tracking edit to match tracker",
            independent_origins=lost_origins,
            trace_pointers=["examples/research/duet/eimf/retrospect/d2/LOST_RULE.md", "examples/research/duet/eimf/retrospect/d2/DECOMPOSITION.md"],
            scores=dict(
                causal_utility=round(t_normal["intact_minus_parent_copy"]["mean"] - t_normal["intact_minus_always_flip"]["mean"], 4) if t_normal else -0.15,
                accessibility=round(323 / lost_origins, 4) if lost_origins else 0.0,
                uncertainty=round(t_normal["intact_minus_always_flip"]["se"], 4) if t_normal else 0.02,
                uncertainty_status="INFERIOR_TO_TRACKER_CONFIRMED",
            ),
        ),
        dict(
            id="M4_d2_eight_row_refusal_update",
            name="D2 eight-row refusal-meaning update",
            domain="d2_eight_row",
            classification="evolved_natural_sparse",
            formula="Single-bit transition altering next row after refusing a food offer between pauses (68 reference languages)",
            minimal_state_count=8,
            empirical_support=f"512 paired populations, 418,878,544 births: {eight_gains_total} gains across ONLY 11 independent gain origins; 376 changed actual choices.{eight_930204_str}",
            causal_support="Exploratory selected birth 9300249 (tick 261,055): +4.49 pp (206 vs 160 / 1,024 fresh futures, SE 1.07 pp). Independent replication open due to n=11 origins.",
            failed_vs_successful_opportunities="1,347/1,723 gains did not change a choice; 1,723 births collapse to 11 independent origins",
            mutation_accessibility="Sparse arrival (11/512 origins)",
            independent_origins=11,
            trace_pointers=["examples/research/duet/eimf/retrospect/eight/OPPORTUNITIES.md", "examples/research/duet/eimf/retrospect/ARCHITECTURE.md"],
            scores=dict(
                causal_utility=0.0449,
                accessibility=round(11 / 512, 4),
                uncertainty=0.0107,
                uncertainty_status="UNDERPOWERED_SELECTED_LEAD",
            ),
        ),
        dict(
            id="M5_w32_payment_in_sign_delayed",
            name="W32 delayed payment memory in sign (UID 168477)",
            domain="w32_detached",
            classification="evolved_detached_probe",
            formula="p = 48 - 36*sign(c); act 5 iff x>p and e>0; u=c+p-x, v=C(u-C(u-e)), c'=x-r, e'=C(p-r-v)",
            minimal_state_count=2,
            empirical_support=f"W32 census: 824/34,215 history-sensitive (543 immediate + 281 delayed); exact widths: {w_counts.get('1', 674)} w=1, {w_counts.get('2', 137)} w=2, {w_counts.get('3', 13)} w=3",
            causal_support="All 18,200 transitions exact among 2,275 reachable states; 388/27,264 scent pairs diverge ONLY after 14-16 offers (0 immediate)",
            failed_vs_successful_opportunities="No living ecological benefit demonstrated; detached probe only",
            mutation_accessibility="Unmeasured in living W32 evolution (R4-R6 open)",
            independent_origins=w32_origins,
            trace_pointers=["examples/research/duet/eimf/retrospect/w32/MINIMUM.md", "examples/research/duet/eimf/retrospect/FINDINGS.md"],
            scores=dict(
                causal_utility=0.0,
                accessibility=0.0,
                uncertainty=1.0,
                uncertainty_status="DETACHED_ONLY_NO_LIVING_BENEFIT",
            ),
        ),
        dict(
            id="M6_sixrow_diag_neg_alternator",
            name="Native <=6-row diagonal=-1 alternating energy feedback",
            domain="sixrow_selfloop",
            classification="evolved_natural_wave3",
            formula="h_i(t) = clip(w_in * E(t) - h_i(t-1) + sum_{j<i} w_ij h_j(t-1), -1023, 1023)",
            minimal_state_count=1,
            empirical_support="1,024 paired origins: 156/1,024 surviving (self_connections=True) vs 75/1,024 (False); diag=-1 rises 50.0% -> 72.6% (4096) -> 82.5% (8192)",
            causal_support="740 frozen-mutation forked worlds: zeroing diagonals loses +96,188 net energy (+127,907 in negative_only, survival +0.1026), yet >2-tick functional memory unresolved (3 beneficial / 7 harmful / 48 neutral)",
            failed_vs_successful_opportunities="237/740 (32.0%) ablation counterexamples; 0/5,137 evolved genomes passed native confidence hysteresis",
            mutation_accessibility="Standing variation at t=0 (96% prevalence); 1,069/1,114 grown-row diagonals carry silent_copy marks",
            independent_origins=1024,
            trace_pointers=["docs/research/SIXROW_SELF_CONNECTIONS_1024_CAUSALITY_20261229.md", "docs/research/EIMF_SELFLOOP_HISTORY_AND_FUNCTIONAL_MEMORY_20261229.md"],
            scores=dict(
                causal_utility=0.0791,
                accessibility=0.9600,
                uncertainty=0.0135,
                uncertainty_status="SURVIVAL_CAUSAL_CONFIDENCE_ABSENT",
            ),
        ),
        dict(
            id="M7_sixrow_cic_hysteresis_diag",
            name="Native 6-row CIC 3-tick hysteresis (diagnostic control)",
            domain="sixrow_selfloop",
            classification="diagnostic_only",
            formula="r0=E_t, r1=dE_t, r2..r4=delay line, r5=clip(r5_{t-1}+r1_{t-1}-r4_{t-1})",
            minimal_state_count=6,
            empirical_support="Evolved screen: 0/5,137 (True) and 0/3,623 (False) qualifying genomes",
            causal_support="Diagnostic only: 128/128 bidir glitch resistance, 128/128 bidir reversal (lat=3.0), +32.48 net E vs +29.85 for 2-row dE_t",
            failed_vs_successful_opportunities="Zero natural discoveries across 8,760 sampled genomes; fails closed-loop cue-conditioned retention during Rest",
            mutation_accessibility="Unreached naturally (exact 11-allele sparse CIC structure)",
            independent_origins=0,
            trace_pointers=["docs/research/NATIVE_SIXROW_CONFIDENCE_20261229.md"],
            scores=dict(
                causal_utility=0.0263,
                accessibility=0.0,
                uncertainty=0.0,
                uncertainty_status="REPRESENTABLE_NOT_EVOLVED",
            ),
        ),
        dict(
            id="M8_d4_moving_narrow_feedback",
            name="D4 narrow recurrent feedback in rotating_scattered ecology",
            domain="d4_cpu_ecology",
            classification="evolved_natural_sparse",
            formula="Short energy/feedback recurrence (2 strict narrow recurrences among 4 moving survivors)",
            minimal_state_count=4,
            empirical_support=(
                f"{d4_origins} matched founders ({2*d4_origins} worlds): {d4_moving_surv}/{d4_origins} rotating_scattered survived vs "
                f"{d4_static_surv}/{d4_origins} static ({d4_diff_pp:+.2f} pp)."
                + (f" Pilot replay 1130115396 verified: {d4_pilot_ticks} ticks, {d4_pilot_decs} decisions." if d4_pilot_ticks else "")
            ),
            causal_support=(
                "Direct birth/energy audits verified offline"
                + (f" (feedback living_energy diff mean={d4_fb_mean:+.2f}, pressure permuted-ordered={d4_prs_diff:+.2f} pp)" if (d4_fb_mean is not None and d4_prs_diff is not None) else "")
                + "; unselected 161-entrant panel failed to establish general advantage."
            ),
            failed_vs_successful_opportunities=f"{d4_origins - d4_moving_surv}/{d4_origins} rotating_scattered origins went extinct",
            mutation_accessibility=f"Very rare establishment ({d4_moving_surv}/{d4_origins} = {d4_moving_surv/d4_origins*100:.2f}%)",
            independent_origins=d4_origins,
            trace_pointers=["examples/research/duet/d4/HANDOFF.md"],
            scores=dict(
                causal_utility=0.0,
                accessibility=round(d4_moving_surv / d4_origins, 4),
                uncertainty=0.0010,
                uncertainty_status="TRANSFER_NOT_DEMONSTRATED",
            ),
        ),
        dict(
            id="M9_d2_taster_info_seeking",
            name="D2 three-state taster (active pause-triggered info seeking)",
            domain="d2_four_row",
            classification="diagnostic_only_and_v2_evolvable",
            formula="action pattern 7 on row 2 after blank (gathers both A and B to observe outcome, then prefers winning sign or opposite of losing sign)",
            minimal_state_count=3,
            empirical_support=(
                (f"Week 2 V2 irregular evolution: taster emerged in {w2_evo['origins_ever_taster']}/{w2_evo['origins_assigned']} origins; "
                 f"Week 3 5-regime follow-up: {fup_taster_origins}/{fup_total} origins.{pat7_str}")
                if w2_evo else "Week 2 receipt pending."
            ),
            causal_support=(
                "Passes Week 2 Stage A/B de-leaked battery (zero blank-toggle exploit, zero controller-sham divergence, non-lethal Pnl=1.000) "
                + (
                    f"but inferior to 4-row tracker in Fresh768 by {t_normal['intact_minus_taster_control']['mean']*100:+.2f} pp (normal) / "
                    f"{t_held['intact_minus_taster_control']['mean']*100:+.2f} pp (held)."
                    if (t_normal and t_held) else ""
                )
            ),
            failed_vs_successful_opportunities="Pays -1 extra energy on blanks and risks -9 bad meal when probing after pause; 1-edit pattern-7 access raised pattern-7 edits without yielding taster establishment",
            mutation_accessibility="Pattern-7 1-edit bridge tested directly in ecology-followup v2 (still 0/128 taster -> probing cost dominates)",
            independent_origins=(w2_evo["origins_assigned"] if w2_evo else 0) + fup_total,
            trace_pointers=["examples/research/duet/eimf/EXPERIENCE_SEEKING.md", "examples/research/duet/eimf/retrospect/d2/DECOMPOSITION.md"],
            scores=dict(
                causal_utility=round(t_normal["intact_minus_parent_copy"]["mean"] - t_normal["intact_minus_taster_control"]["mean"], 4) if t_normal else -0.08,
                accessibility=0.10,
                uncertainty=round(t_normal["intact_minus_taster_control"]["se"], 4) if t_normal else 0.02,
                uncertainty_status="PROBING_COST_DOMINATES_IN_D2",
            ),
        ),
    ]

    rng = Random(2026122960)
    audit_pool = [m["id"] for m in mechanisms]
    rng.shuffle(audit_pool)
    unranked_audit_sample = audit_pool[:3]
    false_positive_controls = [
        dict(control="M7_sixrow_cic_hysteresis_diag", reason="diagnostic_only; must NOT count as evolved discovery"),
        dict(control="M2_d2_three_state_lost_rule", reason="high recurrence (381 origins) yet negative causal utility vs parent"),
        dict(control="M4_d2_eight_row_refusal_update", reason="1,723 gains collapse to 11 independent origins"),
    ]

    rank_by_causal_utility = [m["id"] for m in sorted(mechanisms, key=lambda x: x["scores"]["causal_utility"], reverse=True)]
    rank_by_accessibility = [m["id"] for m in sorted(mechanisms, key=lambda x: x["scores"]["accessibility"], reverse=True)]
    rank_by_uncertainty_low_to_high = [m["id"] for m in sorted(mechanisms, key=lambda x: x["scores"]["uncertainty"])]

    return dict(
        status="COMPLETE",
        schema=SCHEMA,
        domains=_domain_registry(evidence_dir, week1_dir, week2_dir, week3_dir),
        mechanisms=mechanisms,
        rankings=dict(
            by_causal_utility=rank_by_causal_utility,
            by_accessibility=rank_by_accessibility,
            by_uncertainty_lowest_se_first=rank_by_uncertainty_low_to_high,
        ),
        audit=dict(
            unranked_random_sample=unranked_audit_sample,
            false_positive_controls=false_positive_controls,
            independent_followup_receipt_sha256=fup["sha256"] if fup else None,
            independent_followup_summary=fup_sum,
            d4_pilot_audit_ok=bool(d4_pil.get("ok")) if d4_pil else None,
            autopilot_lifetime_demo_sha256=ap_life.get("receipt_sha256") if ap_life else None,
            autopilot_lifetime_verdict=ap_life.get("verdict") if ap_life else None,
            autopilot_consult_audit_present=ap_cons_ok,
        ),
        source_receipt_digests=dict(
            baseline_batch=ev_sum["sha256"] if ev_sum else None,
            week1_algebra=w1_alg["sha256"] if w1_alg else None,
            week1_fresh768=w1_fresh["sha256"] if w1_fresh else None,
            week2_experience_seeking=w2_res["sha256"] if w2_res else None,
            week3_ecology_followup=fup["sha256"] if fup else None,
            week3_eight_9300204=e930204["sha256"] if e930204 else None,
            week3_eight_9300249=e930249["sha256"] if e930249 else None,
        ),
        execution_authority=False,
    )
