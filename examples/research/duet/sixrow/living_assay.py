"""P2 Living Controlled-Exposure Assays for sampled <=6-row descendants.

Tests promising AND random protected pilot descendants (plus baseline and
isolated diagnostic references) inside isolated living copies with:
- Constant resource stock across acquisition and query (zero depletion noise).
- Identical matched disposable physical states at every query probe time
  (deep-copied and verified equal before probing ``cue in {-1, 0, +1}`` and
  ``sham`` vs ``reset`` interventions, never mutating the parent trajectory).
- Full 3 x 3 cross: ``voluntary`` / ``forced_gather`` / ``scrambled`` x
  ``ABA`` / ``BAB`` / ``steady``.
- Explicit representability enforcement (Item 3): every positive control paired
  with an evolutionary experiment must be representable by that experiment's
  inherited architecture (``j < i`` vs ``j <= i``), input mode
  (``native_energy`` vs ``external_signed_evidence``), and native 7-action
  decision rule. Any reference using extra capabilities (e.g., ``j <= i``
  self-loop during a ``j < i`` run, or ``adaptive`` / ``ref_pol``) is
  segregated under ``external_diagnostic_references`` with
  ``representable_by_evolving_arm=False``.
- Explicit input disclosure (Item 5): the signed-evidence 3 x 3 assay feeds
  ``x = 127 * cue * obs_fb`` (``externally_supplied_computation=True``), which
  does NOT exist in native W32 / ``mem::Net`` controller inputs.
- Explicit separation of ``scientific_sha256`` from ``execution_metadata``
  (Item 8).
- Explicit separation of ``exploration``, ``update``, ``retention``,
  ``application``, and ``physical_benefit`` (net energy + survival + accuracy
  over scheduled opportunities).
- Explicit distinction between ``detached_success`` and ``embodied_learning``.
"""
from __future__ import annotations

from copy import deepcopy
import time
from typing import Any

from examples.research.duet.eimf import rev02
from examples.research.duet.eimf import sixrow_accessibility as sa
from examples.research.duet.eimf.records import digest, require

from . import MAX_ROWS
from . import pilot as pmod

SCHEMA = "eiel.sixrow_living_assay.v1"
EXPOSURE_MODES = ("voluntary", "forced_gather", "scrambled")
SCHEDULE_GEOMETRIES = ("ABA", "BAB", "steady")
CONSTANT_STOCK = 48
UPTAKE = 8
UPKEEP = 1
MOVE_COST = 1
REST = 0
GATHER = 5


def make_initial_physical_state(
    *,
    energy: int = 96,
    health: int = 80,
    age: int = 0,
    site: int = 0,
    stock: int = CONSTANT_STOCK,
    uid: int = 1001,
    lifespan: int = 256,
) -> dict[str, int]:
    """Build canonical isolated physical state shared by all matched copies."""
    return {
        "energy": int(energy),
        "health": int(health),
        "age": int(age),
        "site": int(site),
        "x": int(site % 32),
        "y": int(site // 32),
        "stock": int(stock),
        "uid": int(uid),
        "tick": 0,
        "lifespan": int(lifespan),
    }


def assert_physical_state_equal(a: dict[str, int], b: dict[str, int], context: str = "") -> None:
    """Fail-closed invariant ensuring matched disposable physical probe states."""
    require(a == b, f"physical state mismatch {context}: {a!r} != {b!r}")


def build_geometry_schedule(
    geometry: str,
    *,
    dwell: int = 16,
    gap_a: int = 7,
    gap_b: int = 10,
    tail_dwell: int = 16,
) -> dict[str, Any]:
    """Build deterministic ``ABA``, ``BAB``, or ``steady`` schedule with mixed-parity gaps."""
    require(geometry in SCHEDULE_GEOMETRIES, f"unsupported geometry {geometry!r}")
    require(dwell >= 2 and gap_a >= 1 and gap_b >= 1 and tail_dwell >= 2, "invalid phase lengths")
    if geometry == "ABA":
        phases = ((1, dwell, gap_a), (-1, dwell, gap_b), (1, tail_dwell, 0))
    elif geometry == "BAB":
        phases = ((-1, dwell, gap_a), (1, dwell, gap_b), (-1, tail_dwell, 0))
    else:
        phases = ((1, dwell, gap_a), (1, dwell, gap_b), (1, tail_dwell, 0))

    steps: list[dict[str, Any]] = []
    query_points: list[dict[str, Any]] = []
    tick = 0
    for phase_idx, (pol, run_len, gap_len) in enumerate(phases):
        for i in range(run_len):
            cue = 1 if (i % 2 == 0) else -1
            steps.append({
                "tick": tick,
                "phase": phase_idx,
                "polarity": pol,
                "blank": False,
                "cue": cue,
                "phys_fb": cue * pol,
            })
            tick += 1
        query_points.append({
            "label": f"after_phase_{phase_idx}",
            "tick_after": tick,
            "phase": phase_idx,
            "polarity": pol,
            "is_post_blank": False,
            "gap_len": 0,
        })
        if gap_len > 0:
            for _ in range(gap_len):
                steps.append({
                    "tick": tick,
                    "phase": phase_idx,
                    "polarity": pol,
                    "blank": True,
                    "cue": 0,
                    "phys_fb": 0,
                })
                tick += 1
            query_points.append({
                "label": f"after_gap_{phase_idx}",
                "tick_after": tick,
                "phase": phase_idx,
                "polarity": pol,
                "is_post_blank": True,
                "gap_len": gap_len,
            })
    return {
        "geometry": geometry,
        "dwell": dwell,
        "gap_a": gap_a,
        "gap_b": gap_b,
        "tail_dwell": tail_dwell,
        "total_ticks": tick,
        "steps": steps,
        "query_points": query_points,
    }


# ---------------------------------------------------------------------------
# Uniform subject adapter (<=6-row DAG genomes, known positive, diagnostics)
# ---------------------------------------------------------------------------

def _make_subject_adapter(subject: dict[str, Any]) -> dict[str, Any]:
    """Normalize any exported agent or reference control into a uniform adapter."""
    kind = subject.get("reference_kind", "sixrow_dag")
    if kind == "sixrow_selfloop_positive":
        spec = rev02.sixrow_known_positive()
        rows, genes = sa.decode_summed_genes(spec["strands"])
        require(1 <= rows <= MAX_ROWS, "known positive must satisfy <=6 rows")
        policy = rev02.native_policy_weights(slope=7, other_bias=-32)
        return {
            "label": subject.get("label", "ref_sixrow_selfloop_positive"),
            "kind": kind,
            "stratum": subject.get("stratum", "reference_known_positive"),
            "diagnostic_only": True,
            "rows": rows,
            "genes": genes,
            "policy": policy,
            "net": None,
            "init_state": [0] * rows,
            "arm": "reference_positive",
            "origin": subject.get("origin"),
            "uid": subject.get("uid"),
            "protected_origin": False,
        }

    arm = subject["arm"]
    agent = subject["agent"]
    policy = [int(v) for v in agent["native_policy_weights"]]
    net = pmod._agent_dag_net(agent)
    require(0 <= net["rows"] <= MAX_ROWS, f"subject exceeded {MAX_ROWS} rows: {net['rows']}")
    if arm == "adaptive":
        effective_kind = "diagnostic_adaptive"
        init_state = [0]
    elif arm in ("baseline", "inactive", "masked"):
        effective_kind = f"zero_readout_{arm}"
        init_state = [0] * max(1, net["rows"])
    else:
        effective_kind = "sixrow_dag"
        init_state = [0] * net["rows"]
    return {
        "label": subject.get("label", f"{arm}_o{subject['origin']}_u{agent['uid']}_t{subject['tick']}"),
        "kind": effective_kind,
        "stratum": subject.get("stratum", arm),
        "diagnostic_only": bool(subject.get("diagnostic_only", arm in ("inactive", "adaptive"))),
        "rows": net["rows"],
        "genes": None,
        "policy": policy,
        "net": net,
        "init_state": init_state,
        "arm": arm,
        "origin": subject["origin"],
        "tick_sampled": subject["tick"],
        "uid": int(agent["uid"]),
        "generation_depth": int(agent["generation_depth"]),
        "protected_origin": bool(subject.get("protected_origin", False)),
    }


def make_known_positive_reference() -> dict[str, Any]:
    """Isolated 1-row (<=6) self-loop reference control (external diagnostic, NOT j<i representable)."""
    return {
        "reference_kind": "sixrow_selfloop_positive",
        "label": "ref_sixrow_selfloop_positive_1row",
        "stratum": "reference_known_positive",
        "diagnostic_only": True,
        "uses_self_connections": True,
        "input_mode": "external_signed_evidence",
        "externally_supplied_computation": True,
        "external_computation": rev02.EXTERNAL_SIGNED_COMPUTATION,
    }


def verify_subject_representability(
    subject: dict[str, Any],
    *,
    arm_self_connections: bool = False,
    arm_input_mode: str = "external_signed_evidence",
    arm_max_rows: int = MAX_ROWS,
) -> dict[str, Any]:
    """Verify whether a subject/reference is representable by the evolving arm."""
    require(arm_input_mode in ("native_energy", "external_signed_evidence"), f"invalid arm_input_mode {arm_input_mode!r}")
    require(1 <= arm_max_rows <= MAX_ROWS, f"invalid arm_max_rows {arm_max_rows}")
    adapter = _make_subject_adapter(subject)
    kind = adapter["kind"]
    uses_self_connections = kind == "sixrow_selfloop_positive"
    uses_external_table = kind == "diagnostic_adaptive"
    uses_zero_readout_override = kind.startswith("zero_readout_")
    uses_native_7action = True
    subj_input_mode = "external_signed_evidence" if kind != "zero_readout_baseline" else arm_input_mode
    rows = int(adapter["rows"])

    reasons: list[str] = []
    if rows > arm_max_rows:
        reasons.append(f"rows {rows} exceeds arm_max_rows {arm_max_rows}")
    if uses_self_connections and not arm_self_connections:
        reasons.append("requires diagonal self-connection (j <= i) while evolving arm is strictly j < i")
    if uses_external_table:
        reasons.append("uses isolated diagnostic adaptive ref_pol rule outside evolving mem::Net")
    if subj_input_mode == "external_signed_evidence" and arm_input_mode == "native_energy":
        reasons.append("requires externally supplied x=127*cue*obs_fb while evolving arm uses native_energy")
    if adapter["diagnostic_only"] and kind == "zero_readout_inactive":
        reasons.append("isolated diagnostic inactive arm")
    if not uses_native_7action:
        reasons.append("does not use native 7-action decision rule")

    # Even when structurally representable, a diagnostic-only reference is segregated if any reason exists.
    representable = (len(reasons) == 0) and (not uses_external_table) and (
        not (uses_self_connections and not arm_self_connections)
    )
    return {
        "label": adapter["label"],
        "kind": kind,
        "rows": rows,
        "architecture": "j<=i" if uses_self_connections else ("diagnostic_table" if uses_external_table else "j<i"),
        "uses_self_connections": uses_self_connections,
        "uses_external_table": uses_external_table,
        "uses_zero_readout_override": uses_zero_readout_override,
        "uses_native_7action_rule": uses_native_7action,
        "input_mode": subj_input_mode,
        "externally_supplied_computation": (subj_input_mode == "external_signed_evidence"),
        "representable_by_evolving_arm": representable,
        "non_representability_reasons": reasons,
    }


def _adapter_offsets(adapter: dict[str, Any], h: list[int], cue: int) -> list[int]:
    kind = adapter["kind"]
    if kind == "sixrow_selfloop_positive":
        return sa.motor_offsets(adapter["genes"], h, gain=pmod.GAIN)
    if kind == "sixrow_dag":
        return pmod.dag_motor_offsets(adapter["net"], h, gain=pmod.GAIN)
    if kind == "diagnostic_adaptive":
        rp = h[0]
        offsets = [0] * 7
        if cue != 0 and rp != 0:
            pred_pol = 1 if rp == 1 else -1
            if pred_pol * cue > 0:
                offsets[GATHER] = 384
            else:
                offsets[REST] = 384
        return offsets
    return [0] * 7


def _adapter_features(phys: dict[str, int], cue: int) -> list[int]:
    return rev02.native_features(
        cue,
        energy=phys["energy"],
        health=phys["health"],
        stock=phys["stock"],
        age=phys["age"],
        uid=phys["uid"],
        tick=phys["tick"],
    )


def _adapter_choose(adapter: dict[str, Any], phys: dict[str, int], h: list[int], cue: int) -> dict[str, Any]:
    feats = _adapter_features(phys, cue)
    offsets = _adapter_offsets(adapter, h, cue)
    logits, action = pmod.native_logits_from_features(adapter["policy"], feats, offsets)
    other_best = max(logits[a] for a in range(7) if a != GATHER)
    return {
        "action": action,
        "logits": logits,
        "offsets": offsets,
        "gather_margin": logits[GATHER] - other_best,
    }


def _adapter_update(adapter: dict[str, Any], h: list[int], cue: int, obs_fb: int) -> list[int]:
    kind = adapter["kind"]
    if kind == "sixrow_selfloop_positive":
        return sa.step_hidden(adapter["genes"], h, pmod.EVIDENCE_SCALE * cue * obs_fb)
    if kind == "sixrow_dag":
        return pmod.step_dag_net(adapter["net"], h, pmod.EVIDENCE_SCALE * cue * obs_fb)
    if kind == "diagnostic_adaptive":
        if cue != 0 and obs_fb != 0:
            return [1 if cue == obs_fb else 2]
        return h[:]
    if kind == "zero_readout_baseline":
        return h[:]
    # masked/inactive still step internal state with zero readout
    return pmod.step_dag_net(adapter["net"], h, pmod.EVIDENCE_SCALE * cue * obs_fb)


def _probe_matched_snapshot(
    adapter: dict[str, Any],
    phys: dict[str, int],
    h: list[int],
    true_polarity: int,
    *,
    constant_stock: int,
) -> dict[str, Any]:
    """Probe cues (-1, 0, +1) under sham & reset on identical disposable states."""
    frozen_phys = deepcopy(phys)
    frozen_h = list(h)
    zero_h = [0] * len(frozen_h)
    results: dict[str, Any] = {}
    for arm_name, probe_h_template in (("sham", frozen_h), ("reset", zero_h)):
        cue_records = {}
        for cue in (-1, 0, 1):
            p_copy = deepcopy(frozen_phys)
            h_copy = list(probe_h_template)
            assert_physical_state_equal(p_copy, frozen_phys, context=f"probe_{arm_name}_c{cue}")
            require(p_copy["stock"] == constant_stock, "stock drifted at probe time")
            dec = _adapter_choose(adapter, p_copy, h_copy, cue)
            # Disposable probe must never mutate frozen parent state.
            assert_physical_state_equal(p_copy, frozen_phys, context=f"post_probe_{arm_name}_c{cue}")
            cue_records[str(cue)] = dec
        ok_pos = (cue_records["1"]["action"] == GATHER) if true_polarity > 0 else (cue_records["1"]["action"] != GATHER)
        ok_neg = (cue_records["-1"]["action"] == GATHER) if true_polarity < 0 else (cue_records["-1"]["action"] != GATHER)
        ok_mid = (cue_records["0"]["action"] == GATHER) if true_polarity > 0 else (cue_records["0"]["action"] != GATHER)
        results[arm_name] = {
            "actions": [cue_records["-1"]["action"], cue_records["0"]["action"], cue_records["1"]["action"]],
            "gather_margins": [
                cue_records["-1"]["gather_margin"],
                cue_records["0"]["gather_margin"],
                cue_records["1"]["gather_margin"],
            ],
            "anchor_both_correct": bool(ok_pos and ok_neg),
            "anchor_correct_fraction": (int(ok_pos) + int(ok_neg)) / 2.0,
            "middle_correct": bool(ok_mid),
            "all_three_correct": bool(ok_pos and ok_neg and ok_mid),
        }
    assert_physical_state_equal(phys, frozen_phys, context="parent_phys_unmodified")
    require(h == frozen_h, "parent hidden state modified by probe")
    return {
        "true_polarity": true_polarity,
        "state_snapshot": frozen_h,
        "physical_snapshot_digest": digest(frozen_phys),
        "stock": frozen_phys["stock"],
        "sham": results["sham"],
        "reset": results["reset"],
    }


def run_single_living_cell(
    adapter: dict[str, Any],
    exposure_mode: str,
    schedule_spec: dict[str, Any],
    *,
    init_phys: dict[str, int] | None = None,
    constant_stock: int = CONSTANT_STOCK,
    uptake: int = UPTAKE,
) -> dict[str, Any]:
    """Run one ``(exposure_mode, geometry)`` isolated living copy with constant stock."""
    require(exposure_mode in EXPOSURE_MODES, f"invalid exposure_mode {exposure_mode!r}")
    phys = make_initial_physical_state(stock=constant_stock) if init_phys is None else deepcopy(init_phys)
    require(phys["stock"] == constant_stock, "initial stock must match constant_stock")
    init_energy = phys["energy"]
    h = list(adapter["init_state"])
    alive = True
    death_tick: int | None = None

    # Exposure / exploration trackers
    scheduled_non_blank = 0
    gathers = 0
    good_gathers = 0
    bad_gathers = 0
    correct_decisions_over_scheduled = 0
    info_fb_steps = 0
    markers_bits = 0
    fb_bits = 0
    pol_bits = 0

    query_map: dict[int, dict[str, Any]] = {qp["tick_after"]: qp for qp in schedule_spec["query_points"]}
    query_records: list[dict[str, Any]] = []
    phase_states: dict[int, list[int]] = {}
    gap_retention: list[dict[str, Any]] = []

    for step in schedule_spec["steps"]:
        tick = int(step["tick"])
        cue = int(step["cue"])
        phys_fb = int(step["phys_fb"])
        pol = int(step["polarity"])
        blank = bool(step["blank"])
        require(phys["stock"] == constant_stock, "constant stock invariant violated during acquisition")
        if not blank:
            scheduled_non_blank += 1
            markers_bits |= 1 if cue < 0 else 2

        if alive:
            vol_dec = _adapter_choose(adapter, phys, h, cue)
            if exposure_mode == "voluntary":
                action = vol_dec["action"]
                obs_fb = phys_fb if (action == GATHER and not blank) else 0
            elif exposure_mode == "forced_gather":
                action = GATHER if not blank else REST
                obs_fb = phys_fb if not blank else 0
            else:  # scrambled: matched forced exposure count with parity-flipped feedback
                action = GATHER if not blank else REST
                obs_fb = ((-phys_fb if (tick % 2 == 1) else phys_fb) if not blank else 0)

            # Scheduled-opportunity correctness: gather on good marker, avoid on bad marker.
            if not blank:
                is_good_cue = (phys_fb > 0)
                if (is_good_cue and action == GATHER) or ((not is_good_cue) and action != GATHER):
                    correct_decisions_over_scheduled += 1

            # Physical energy / health accounting (zero stock depletion!).
            energy = phys["energy"] - UPKEEP
            health = phys["health"]
            if action == REST:
                energy += 1
            elif 1 <= action <= 4:
                dx, dy = {1: (0, -1), 2: (1, 0), 3: (0, 1), 4: (-1, 0)}[action]
                phys["x"] = (phys["x"] + dx) % 32
                phys["y"] = (phys["y"] + dy) % 32
                phys["site"] = phys["x"] + 32 * phys["y"]
                energy -= MOVE_COST
            elif action == GATHER:
                gathers += 1
                if not blank:
                    if phys_fb > 0:
                        energy += uptake
                        good_gathers += 1
                        fb_bits |= 2
                    else:
                        energy -= uptake
                        bad_gathers += 1
                        fb_bits |= 1
                        health -= 1
                    pol_bits |= 1 if pol < 0 else 2
                    if obs_fb != 0:
                        info_fb_steps += 1
            phys["energy"] = energy
            phys["health"] = health
            phys["age"] += 1
            phys["tick"] = tick + 1

            h = _adapter_update(adapter, h, cue, obs_fb)
            if phys["energy"] <= 0 or phys["health"] <= 0 or phys["age"] >= phys["lifespan"]:
                alive = False
                death_tick = tick

        tick_after = tick + 1
        qp = query_map.get(tick_after)
        if qp is not None:
            probe = _probe_matched_snapshot(
                adapter, phys, h, int(qp["polarity"]), constant_stock=constant_stock
            )
            rec = {
                "label": qp["label"],
                "tick_after": tick_after,
                "phase": qp["phase"],
                "is_post_blank": qp["is_post_blank"],
                "gap_len": qp["gap_len"],
                "alive_at_query": alive,
                "probe": probe,
            }
            query_records.append(rec)
            if not qp["is_post_blank"]:
                phase_states[qp["phase"]] = list(h)
            else:
                before_h = phase_states.get(qp["phase"], [])
                before_sig = [1 if v > 0 else (-1 if v < 0 else 0) for v in before_h]
                after_sig = [1 if v > 0 else (-1 if v < 0 else 0) for v in h]
                nonzero_before = any(v != 0 for v in before_sig)
                gap_retention.append({
                    "gap_len": qp["gap_len"],
                    "phase": qp["phase"],
                    "exact_preserved": bool(nonzero_before and before_h == h),
                    "sign_preserved": bool(nonzero_before and before_sig == after_sig),
                    "nonzero_before_gap": nonzero_before,
                    "post_blank_all_three": probe["sham"]["all_three_correct"],
                    "post_blank_middle": probe["sham"]["middle_correct"],
                    "post_blank_sham_minus_reset_anchor": (
                        probe["sham"]["anchor_correct_fraction"] - probe["reset"]["anchor_correct_fraction"]
                    ),
                    "post_blank_sham_minus_reset_mid": (
                        int(probe["sham"]["middle_correct"]) - int(probe["reset"]["middle_correct"])
                    ),
                })

    # Separated 5-pillar metrics.
    s0 = phase_states.get(0, [])
    s1 = phase_states.get(1, [])
    h_diff = sum(abs(a - b) for a, b in zip(s0, s1)) if (s0 and s1 and len(s0) == len(s1)) else 0
    phase_probes = [q for q in query_records if not q["is_post_blank"]]
    anchor_acc_sham = sum(q["probe"]["sham"]["anchor_correct_fraction"] for q in phase_probes) / max(1, len(phase_probes))
    anchor_acc_reset = sum(q["probe"]["reset"]["anchor_correct_fraction"] for q in phase_probes) / max(1, len(phase_probes))
    mid_acc_sham = sum(int(q["probe"]["sham"]["middle_correct"]) for q in phase_probes) / max(1, len(phase_probes))
    mid_acc_reset = sum(int(q["probe"]["reset"]["middle_correct"]) for q in phase_probes) / max(1, len(phase_probes))
    all3_acc_sham = sum(int(q["probe"]["sham"]["all_three_correct"]) for q in phase_probes) / max(1, len(phase_probes))
    all3_acc_reset = sum(int(q["probe"]["reset"]["all_three_correct"]) for q in phase_probes) / max(1, len(phase_probes))
    # Action or logit shift between phase 0 and phase 1 on identical cue=0 query!
    q0 = phase_probes[0]["probe"]["sham"] if len(phase_probes) >= 1 else None
    q1 = phase_probes[1]["probe"]["sham"] if len(phase_probes) >= 2 else None
    shift_detected = bool(q0 is not None and q1 is not None and q0["actions"] != q1["actions"])
    mid_shift_aligned = False
    if q0 is not None and q1 is not None and schedule_spec["geometry"] in ("ABA", "BAB"):
        p0 = phase_probes[0]["probe"]["true_polarity"]
        p1 = phase_probes[1]["probe"]["true_polarity"]
        if p0 != p1:
            mid_shift_aligned = bool(q0["middle_correct"] and q1["middle_correct"] and q0["actions"][1] != q1["actions"][1])
    anchor_reversal_aligned = bool(
        q0 is not None and q1 is not None
        and schedule_spec["geometry"] in ("ABA", "BAB")
        and q0["anchor_both_correct"] and q1["anchor_both_correct"]
    )
    retained_all_gaps = bool(gap_retention) and all(g["sign_preserved"] for g in gap_retention)

    return {
        "exposure_mode": exposure_mode,
        "geometry": schedule_spec["geometry"],
        "constant_stock": constant_stock,
        "exploration": {
            "scheduled_non_blank": scheduled_non_blank,
            "gathers": gathers,
            "gather_rate": gathers / max(1, scheduled_non_blank),
            "informative_feedback_steps": info_fb_steps,
            "both_markers_exposed": (markers_bits == 3),
            "both_feedback_signs_exposed": (fb_bits == 3),
            "both_polarities_exposed": (pol_bits == 3),
        },
        "update": {
            "state_nonzero_after_phase0": any(v != 0 for v in s0),
            "state_nonzero_after_phase1": any(v != 0 for v in s1),
            "state_changed_phase0_to_phase1": (s0 != s1),
            "h_l1_change_phase0_to_phase1": h_diff,
        },
        "retention": {
            "gaps": gap_retention,
            "all_gaps_sign_preserved": retained_all_gaps,
            "post_blank_middle_accuracy": (
                sum(int(g["post_blank_middle"]) for g in gap_retention) / max(1, len(gap_retention))
            ),
            "post_blank_all_three_accuracy": (
                sum(int(g["post_blank_all_three"]) for g in gap_retention) / max(1, len(gap_retention))
            ),
        },
        "application": {
            "query_points_evaluated": len(phase_probes),
            "anchor_accuracy_sham": anchor_acc_sham,
            "anchor_accuracy_reset": anchor_acc_reset,
            "middle_accuracy_sham": mid_acc_sham,
            "middle_accuracy_reset": mid_acc_reset,
            "all_three_accuracy_sham": all3_acc_sham,
            "all_three_accuracy_reset": all3_acc_reset,
            "sham_minus_reset_anchor": anchor_acc_sham - anchor_acc_reset,
            "sham_minus_reset_middle": mid_acc_sham - mid_acc_reset,
            "sham_minus_reset_all_three": all3_acc_sham - all3_acc_reset,
            "phase0_to_phase1_action_shift": shift_detected,
            "middle_shift_polarity_aligned": mid_shift_aligned,
            "anchor_reversal_polarity_aligned": anchor_reversal_aligned,
        },
        "physical_benefit": {
            "initial_energy": init_energy,
            "final_energy": phys["energy"],
            "net_energy": phys["energy"] - init_energy,
            "final_health": phys["health"],
            "alive": alive,
            "death_tick": death_tick,
            "good_gathers": good_gathers,
            "bad_gathers": bad_gathers,
            "scheduled_opportunities": scheduled_non_blank,
            "accuracy_over_scheduled_opportunities": correct_decisions_over_scheduled / max(1, scheduled_non_blank),
        },
        "queries": query_records,
    }


def evaluate_subject_living_matrix(
    subject: dict[str, Any],
    *,
    dwell: int = 16,
    gap_a: int = 7,
    gap_b: int = 10,
    tail_dwell: int = 16,
    constant_stock: int = CONSTANT_STOCK,
) -> dict[str, Any]:
    """Run full 3 x 3 living controlled-exposure matrix for one subject."""
    adapter = _make_subject_adapter(subject)
    init_phys = make_initial_physical_state(stock=constant_stock)
    schedules = {
        geom: build_geometry_schedule(geom, dwell=dwell, gap_a=gap_a, gap_b=gap_b, tail_dwell=tail_dwell)
        for geom in SCHEDULE_GEOMETRIES
    }
    matrix: dict[str, dict[str, Any]] = {}
    for mode in EXPOSURE_MODES:
        matrix[mode] = {}
        for geom in SCHEDULE_GEOMETRIES:
            cell = run_single_living_cell(
                adapter, mode, schedules[geom],
                init_phys=deepcopy(init_phys),
                constant_stock=constant_stock,
            )
            matrix[mode][geom] = cell

    # Paired cross-mode comparisons (averaged over ABA & BAB reversal geometries).
    def _rev_mean(mode: str, section: str, key: str) -> float:
        return 0.5 * (matrix[mode]["ABA"][section][key] + matrix[mode]["BAB"][section][key])

    vol_info = _rev_mean("voluntary", "exploration", "informative_feedback_steps")
    frc_info = _rev_mean("forced_gather", "exploration", "informative_feedback_steps")
    vol_mid_acc = _rev_mean("voluntary", "application", "middle_accuracy_sham")
    frc_mid_acc = _rev_mean("forced_gather", "application", "middle_accuracy_sham")
    scr_mid_acc = _rev_mean("scrambled", "application", "middle_accuracy_sham")
    vol_anc_acc = _rev_mean("voluntary", "application", "anchor_accuracy_sham")
    frc_anc_acc = _rev_mean("forced_gather", "application", "anchor_accuracy_sham")
    scr_anc_acc = _rev_mean("scrambled", "application", "anchor_accuracy_sham")
    vol_sr_mid = _rev_mean("voluntary", "application", "sham_minus_reset_middle")
    frc_sr_mid = _rev_mean("forced_gather", "application", "sham_minus_reset_middle")
    vol_sr_anc = _rev_mean("voluntary", "application", "sham_minus_reset_anchor")
    frc_sr_anc = _rev_mean("forced_gather", "application", "sham_minus_reset_anchor")
    vol_net_e = _rev_mean("voluntary", "physical_benefit", "net_energy")
    frc_net_e = _rev_mean("forced_gather", "physical_benefit", "net_energy")
    scr_net_e = _rev_mean("scrambled", "physical_benefit", "net_energy")
    vol_sched_acc = _rev_mean("voluntary", "physical_benefit", "accuracy_over_scheduled_opportunities")
    scr_sched_acc = _rev_mean("scrambled", "physical_benefit", "accuracy_over_scheduled_opportunities")

    vol_alive_rev = bool(matrix["voluntary"]["ABA"]["physical_benefit"]["alive"] and matrix["voluntary"]["BAB"]["physical_benefit"]["alive"])
    frc_ret_rev = bool(matrix["forced_gather"]["ABA"]["retention"]["all_gaps_sign_preserved"] and matrix["forced_gather"]["BAB"]["retention"]["all_gaps_sign_preserved"])
    vol_ret_rev = bool(matrix["voluntary"]["ABA"]["retention"]["all_gaps_sign_preserved"] and matrix["voluntary"]["BAB"]["retention"]["all_gaps_sign_preserved"])

    # Separate detached success (forced_gather) from embodied learning (voluntary + benefit + survival).
    frc_signal = max(frc_mid_acc - scr_mid_acc, frc_anc_acc - scr_anc_acc)
    frc_sr = max(frc_sr_mid, frc_sr_anc)
    vol_signal = max(vol_mid_acc - scr_mid_acc, vol_anc_acc - scr_anc_acc)
    vol_sr = max(vol_sr_mid, vol_sr_anc)
    detached_success = bool(frc_signal >= 0.25 and frc_sr >= 0.20 and frc_ret_rev)
    embodied_learning = bool(
        detached_success
        and vol_signal >= 0.25
        and vol_sr >= 0.20
        and vol_ret_rev
        and vol_alive_rev
        and (vol_net_e > scr_net_e)
        and (vol_sched_acc > scr_sched_acc)
    )
    if embodied_learning:
        learning_class = "embodied_learning"
    elif detached_success and vol_info < 0.5 * frc_info:
        learning_class = "detached_only_exploration_blocked"
    elif detached_success:
        learning_class = "detached_only_no_physical_benefit"
    elif frc_signal >= 0.25 and not frc_ret_rev:
        learning_class = "reactive_without_blank_retention"
    else:
        learning_class = "none"

    return {
        "label": adapter["label"],
        "kind": adapter["kind"],
        "stratum": adapter["stratum"],
        "diagnostic_only": adapter["diagnostic_only"],
        "arm": adapter["arm"],
        "origin": adapter["origin"],
        "uid": adapter["uid"],
        "protected_origin": adapter["protected_origin"],
        "rows": adapter["rows"],
        "matrix": {
            m: {
                g: {k: v for k, v in matrix[m][g].items() if k != "queries"}
                for g in SCHEDULE_GEOMETRIES
            }
            for m in EXPOSURE_MODES
        },
        "separated_contrasts_reversal_mean": {
            "exploration_gap_forced_minus_voluntary": frc_info - vol_info,
            "voluntary_info_feedback": vol_info,
            "forced_info_feedback": frc_info,
            "forced_minus_scrambled_middle_acc": frc_mid_acc - scr_mid_acc,
            "forced_minus_scrambled_anchor_acc": frc_anc_acc - scr_anc_acc,
            "voluntary_minus_scrambled_middle_acc": vol_mid_acc - scr_mid_acc,
            "voluntary_minus_scrambled_anchor_acc": vol_anc_acc - scr_anc_acc,
            "forced_minus_voluntary_middle_acc": frc_mid_acc - vol_mid_acc,
            "forced_minus_voluntary_anchor_acc": frc_anc_acc - vol_anc_acc,
            "forced_sham_minus_reset_middle": frc_sr_mid,
            "forced_sham_minus_reset_anchor": frc_sr_anc,
            "voluntary_sham_minus_reset_middle": vol_sr_mid,
            "voluntary_sham_minus_reset_anchor": vol_sr_anc,
            "voluntary_net_energy": vol_net_e,
            "forced_net_energy": frc_net_e,
            "scrambled_net_energy": scr_net_e,
            "voluntary_minus_scrambled_net_energy": vol_net_e - scr_net_e,
            "voluntary_scheduled_accuracy": vol_sched_acc,
            "scrambled_scheduled_accuracy": scr_sched_acc,
            "voluntary_alive_both_reversals": vol_alive_rev,
            "forced_retained_both_reversals": frc_ret_rev,
            "voluntary_retained_both_reversals": vol_ret_rev,
        },
        "detached_success": detached_success,
        "embodied_learning": embodied_learning,
        "learning_class": learning_class,
    }


def run_living_assay_suite(
    subjects: list[dict[str, Any]],
    *,
    include_known_positive: bool = True,
    paired_positive_controls: list[dict[str, Any]] | None = None,
    arm_self_connections: bool = False,
    arm_input_mode: str = "external_signed_evidence",
    dwell: int = 16,
    gap_a: int = 7,
    gap_b: int = 10,
    tail_dwell: int = 16,
    constant_stock: int = CONSTANT_STOCK,
) -> dict[str, Any]:
    """Run controlled-exposure living assay suite with strict representability segregation."""
    t0 = time.perf_counter()
    # Fail-closed: any explicitly paired positive control MUST be representable by the evolving arm.
    checked_paired_positives: list[dict[str, Any]] = []
    for pc in (paired_positive_controls or []):
        rep = verify_subject_representability(
            pc,
            arm_self_connections=arm_self_connections,
            arm_input_mode=arm_input_mode,
        )
        require(
            rep["representable_by_evolving_arm"],
            f"paired positive control {rep['label']!r} is NOT representable by evolving arm: "
            f"{rep['non_representability_reasons']}",
        )
        checked_paired_positives.append(pc)

    all_inputs = list(subjects) + checked_paired_positives
    if include_known_positive:
        all_inputs.append(make_known_positive_reference())
    results: list[dict[str, Any]] = []
    external_diagnostic_refs: list[dict[str, Any]] = []
    paired_positive_results: list[dict[str, Any]] = []
    paired_labels = {
        _make_subject_adapter(pc)["label"] for pc in checked_paired_positives
    }
    for subj in all_inputs:
        rep = verify_subject_representability(
            subj,
            arm_self_connections=arm_self_connections,
            arm_input_mode=arm_input_mode,
        )
        res = evaluate_subject_living_matrix(
            subj,
            dwell=dwell,
            gap_a=gap_a,
            gap_b=gap_b,
            tail_dwell=tail_dwell,
            constant_stock=constant_stock,
        )
        res["representability"] = rep
        res["representable_by_evolving_arm"] = rep["representable_by_evolving_arm"]
        results.append(res)
        if res["label"] in paired_labels:
            paired_positive_results.append(res)
        elif (not rep["representable_by_evolving_arm"]) or res["diagnostic_only"]:
            external_diagnostic_refs.append(res)

    evolving_res = [r for r in results if not r["diagnostic_only"] and r["arm"] == "active"]
    diag_res = [r for r in results if r["diagnostic_only"]]
    scientific_body = {
        "schema": SCHEMA,
        "execution_authority": False,
        "experimental_status": "unqualified",
        "evolving_arm_contract": {
            "max_rows": MAX_ROWS,
            "self_connections": bool(arm_self_connections),
            "architecture": "j<=i" if arm_self_connections else "j<i",
            "input_mode": arm_input_mode,
            "native_7action_decision_rule": True,
        },
        "assay_input_mode": "external_signed_evidence",
        "externally_supplied_computation": True,
        "external_computation": rev02.EXTERNAL_SIGNED_COMPUTATION,
        "exposure_modes": list(EXPOSURE_MODES),
        "schedule_geometries": list(SCHEDULE_GEOMETRIES),
        "constant_stock": constant_stock,
        "phase_config": {"dwell": dwell, "gap_a": gap_a, "gap_b": gap_b, "tail_dwell": tail_dwell},
        "n_subjects": len(results),
        "n_active_evolving_subjects": len(evolving_res),
        "n_diagnostic_subjects": len(diag_res),
        "n_paired_representable_positive_controls": len(paired_positive_results),
        "n_external_diagnostic_references": len(external_diagnostic_refs),
        "active_detached_successes": sum(1 for r in evolving_res if r["detached_success"]),
        "active_embodied_learnings": sum(1 for r in evolving_res if r["embodied_learning"]),
        "paired_representable_positive_controls": paired_positive_results,
        "external_diagnostic_references": external_diagnostic_refs,
        "subjects": results,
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
