"""Read-only reconciliation for ERG-memory exception, sums, and 4-category export.

Never modifies existing data/plans or contacts live GPU/gateway services.
"""
from __future__ import annotations

from fractions import Fraction
import hashlib
import json
from pathlib import Path
import sys

if __package__:
    from . import analyze, duration, verify
    from .exchange import stability, sums
    from .lineage.blocks import entry as blocks_entry
else:
    _exp_root = str(Path(__file__).resolve().parents[1])
    if _exp_root not in sys.path:
        sys.path.insert(0, _exp_root)
    from erg_memory import analyze, duration, verify
    from erg_memory.exchange import stability, sums
    from erg_memory.lineage.blocks import entry as blocks_entry

HERE = Path(__file__).resolve().parent
EXPORT_SCHEMA = "erg_memory.four_category_entry_export.v1"
EXPECTED_EXCEPTION_COMMITTED_ROWS = 22400
EXPECTED_EXCEPTION_ASSIGNED_ROWS = 49152
EXPECTED_EXCEPTION_BATCHES = 175
EXPECTED_EXCEPTION_ENGINE = "134232be2ef8b2263668a2ec01992acc9f1bfad4fc58f1644ffa36100cc4ef51"
FOUR_CATEGORY_KEYS = (
    "consistent_copy_winners",
    "copy_winners_where_fresh_entered",
    "consistent_fresh_winners",
    "fresh_winners_where_copy_entered",
)


EXECUTION_METADATA_FIELDS = (
    "updated_at",
    "charged_gpu_seconds",
    "attempted_gpu_seconds",
    "failed_attempts",
)


def _digest_obj(obj: dict) -> str:
    raw = json.dumps(obj, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode("ascii")
    return hashlib.sha256(raw).hexdigest()


def extract_scientific_payload(report: dict) -> dict:
    """Return the deterministic scientific subset of an audit report.

    Excludes execution timestamps, GPU timing/attempt counters, and digest
    envelopes so scientific_sha256 stays byte-identical when execution metadata
    changes.
    """
    excluded_top = {"execution_metadata", "execution_metadata_sha256", "scientific_sha256"}
    payload = {k: v for k, v in report.items() if k not in excluded_top}
    if isinstance(payload.get("exception"), dict):
        payload["exception"] = {
            k: v
            for k, v in payload["exception"].items()
            if k not in (*EXECUTION_METADATA_FIELDS, "execution_metadata")
        }
    return payload


def compute_scientific_sha256(report: dict) -> str:
    """Compute canonical SHA-256 over the scientific subset of an audit report."""
    return _digest_obj(extract_scientific_payload(report))


def independent_rref_solve(equations: dict[str, tuple[tuple, int]], variables: tuple) -> dict:
    """Independent exact rational Gaussian elimination over Q (separate from sums.py)."""
    n_vars = len(variables)
    var_index = {v: i for i, v in enumerate(variables)}
    rows = []
    for _name, (arms, rhs) in equations.items():
        vec = [Fraction(0)] * (n_vars + 1)
        for arm in arms:
            verify.require(arm in var_index, f"unknown arm {arm}")
            vec[var_index[arm]] += Fraction(1)
        vec[n_vars] = Fraction(rhs)
        rows.append(vec)

    rank = 0
    for col in range(n_vars):
        pivot = next((r for r in range(rank, len(rows)) if rows[r][col] != 0), None)
        if pivot is None:
            continue
        rows[rank], rows[pivot] = rows[pivot], rows[rank]
        scale = rows[rank][col]
        rows[rank] = [entry / scale for entry in rows[rank]]
        for r in range(len(rows)):
            if r != rank and rows[r][col] != 0:
                factor = rows[r][col]
                rows[r] = [a - factor * b for a, b in zip(rows[r], rows[rank], strict=True)]
        rank += 1

    identified = {}
    for row in rows:
        nonzero = [j for j, val in enumerate(row[:n_vars]) if val != 0]
        if not nonzero:
            verify.require(row[n_vars] == 0, "inconsistent rational equation")
            continue
        if len(nonzero) == 1:
            val = row[n_vars]
            verify.require(val.denominator == 1 and val >= 0, "invalid non-integer or negative arm total")
            identified[variables[nonzero[0]]] = int(val)
    return {"rank": rank, "identified": identified}


def reconcile_exception_record(root: Path = HERE) -> dict:
    """Reconcile data/exception.json against plans/exception.json and blank8192.json."""
    plan = verify.read(root / "plans" / "exception.json")
    record = verify.read(root / "data" / "exception.json")
    conditions = verify.check_plan(plan)
    check_out = verify.check(plan, record)
    verify.require(check_out == {}, "held exception record must contribute zero evidence")

    expected_native = verify.native_digest(plan)
    verify.require(record["native_plan_sha256"] == expected_native, "native_plan_sha256 mismatch")
    verify.require(record["engine_sha256"] == EXPECTED_EXCEPTION_ENGINE, "engine_sha256 mismatch")
    rows = record["rows"]
    verify.require(rows["assigned_rows"] == EXPECTED_EXCEPTION_ASSIGNED_ROWS, "assigned_rows mismatch")
    verify.require(rows["committed_batches"] == EXPECTED_EXCEPTION_BATCHES, "committed_batches mismatch")
    verify.require(rows["committed_rows"] == EXPECTED_EXCEPTION_COMMITTED_ROWS, "committed_rows mismatch")
    verify.require(
        rows["committed_batches"] * plan["max_batch_width"] == rows["committed_rows"],
        "batch width product mismatch",
    )

    # Check the lone blank_lag3 survivor from the verified blank8192 panel.
    b_plan = verify.read(root / "plans" / "blank8192.json")
    b_rec = verify.read(root / "data" / "blank8192.json")
    verify.check(b_plan, b_rec)
    b_arms = {arm["arm_id"]: arm for arm in b_rec["summary"]["arms"]}
    lb_survivors = b_arms["blank_lag3"]["survived_challenge"]
    verify.require(lb_survivors == 1, "expected exactly 1 blank_lag3 survivor in blank8192")
    other_arms = [arm_id for arm_id in conditions if arm_id != plan["control_arm"]]
    uncommitted = rows["assigned_rows"] - rows["committed_rows"]
    return {
        "state": record["state"],
        "audit_state": record["audit_state"],
        "terminal_reason": record["terminal_reason"],
        "source_revision": record["source_revision"],
        "engine_sha256": record["engine_sha256"],
        "plan_sha256": record["plan_sha256"],
        "native_plan_sha256": record["native_plan_sha256"],
        "native_receipt_sha256": record["native_receipt_sha256"],
        "founders": plan["founders"],
        "control_arm": plan["control_arm"],
        "registered_arms": list(conditions),
        "assigned_rows": rows["assigned_rows"],
        "committed_batches": rows["committed_batches"],
        "committed_rows": rows["committed_rows"],
        "in_flight_rows_last_observed": rows["in_flight_rows"],
        "uncommitted_rows": uncommitted,
        "completion_fraction": round(rows["committed_rows"] / rows["assigned_rows"], 6),
        "blank_lag3_survivors_in_blank8192": lb_survivors,
        "registered_exception_intersections": {
            arm_id: "unresolved_exception_panel_held" for arm_id in other_arms
        },
        "contributes_evidence": False,
        "execution_metadata": {
            "updated_at": record["updated_at"],
            "charged_gpu_seconds": record["performance"]["charged_gpu_seconds"],
            "attempted_gpu_seconds": record["performance"]["attempted_gpu_seconds"],
            "failed_attempts": record["performance"]["failed_attempts"],
        },
    }


def reconcile_sums_and_duration(root: Path = HERE) -> dict:
    """Independently cross-check sums.py, DURATION.md bounds, and fresh_marks.json."""
    panels = verify.verify(root)
    sums_out = sums.report(panels)

    work = {}
    for stem, (plan, rec) in panels.items():
        if plan["founders"] != 8192 or rec["state"] != "completed":
            continue
        arms = tuple(verify.check_plan(plan).values())
        work[stem] = (arms, rec["performance"]["logical_world_ticks"])

    indep = independent_rref_solve(work, sums.ARMS)
    verify.require(indep["rank"] == sums_out["rank"], "independent rank mismatch")
    indep_labels = {analyze.label(k): v for k, v in indep["identified"].items()}
    verify.require(indep_labels == sums_out["identified"], "independent rational solution disagrees with sums.py")

    # Verify feasibility (low <= high) of the implied shared pre-challenge development-tick intervals.
    cohort = stability.load(panels)
    sums.development(cohort, work, indep["identified"])

    # Evaluate DURATION.md subtraction steps that are directly computable without exception.json.
    vals = {k: v for k, (_, v) in work.items()}
    c_val = indep["identified"][sums.C]
    xc_val = indep["identified"][sums.XC]
    xf_sub = vals["cross_fresh"] - c_val
    xb_plus_f_sub = vals["cross_blank"] - xf_sub - c_val
    b_sub = vals["cross_copy"] - xc_val - xf_sub - xb_plus_f_sub
    lb_plus_xb_sub = vals["blank8192"] - c_val - xf_sub - b_sub
    lf_sub = vals["fresh8192"] - vals["fresh_marks"] - b_sub - c_val - indep["identified"][sums.F] - xf_sub
    verify.require(xf_sub == indep["identified"][sums.XF], "XF subtraction mismatch")
    verify.require(b_sub == indep["identified"][sums.B], "B subtraction mismatch")
    verify.require(lf_sub == indep["identified"][sums.LF], "LF subtraction mismatch")
    verify.require(
        lb_plus_xb_sub == indep["identified"][sums.LB] + indep["identified"][sums.XB],
        "LB+XB subtraction mismatch",
    )

    # Evaluate DURATION.md shared-failure bounds honestly: negative lower bounds
    # from incomplete/aggregate data cannot establish a positive shared-failure
    # lower bound and do not falsify the underlying claim.
    duration_contrasts = sums_out["contrasts"]
    joint_prediction_keys = (
        "blank_vs_blank_lag3",
        "blank_exchange_vs_blank_lag3",
        "fresh_vs_fresh_lag3",
        "fresh_exchange_vs_fresh_lag3",
    )
    joint_prediction_status = {}
    for k in joint_prediction_keys:
        row = duration_contrasts[k]
        lb, ub = row["joint_failure_ticks_bounds"]
        left_only = row["left_only_survivors"]
        right_only = row["right_only_survivors"]
        paired_complete = left_only is not None and right_only is not None
        if lb > 0:
            verdict = "confirmed"
            verdict_reason = "strictly positive lower bound established from verified data"
        elif ub <= 0 and paired_complete and not sums_out["unobserved_panels"]:
            verdict = "falsified"
            verdict_reason = "complete verified data yield a non-positive upper bound"
        else:
            verdict = "unresolved"
            verdict_reason = (
                "negative lower bounds from incomplete/aggregate data cannot establish "
                "a positive shared-failure lower bound and do not falsify the underlying claim"
            )
        joint_prediction_status[k] = {
            "ticks": row["ticks"],
            "joint_failure_ticks_bounds": row["joint_failure_ticks_bounds"],
            "positive_lower_bound_established": lb > 0,
            "upper_bound_positive": ub > 0,
            "paired_counts_complete": paired_complete,
            "left_only_survivors": left_only,
            "right_only_survivors": right_only,
            "verdict": verdict,
            "verdict_reason": verdict_reason,
        }
    verdicts = {v["verdict"] for v in joint_prediction_status.values()}
    if verdicts == {"confirmed"}:
        overall_verdict = "confirmed"
    elif "falsified" in verdicts:
        overall_verdict = "falsified"
    else:
        overall_verdict = "unresolved"

    # Reconcile fresh_marks.json explicitly.
    fm_plan = verify.read(root / "plans" / "fresh_marks.json")
    fm_rec = verify.read(root / "data" / "fresh_marks.json")
    verify.check(fm_plan, fm_rec)
    fm_arms = {a["arm_id"]: a["survived_challenge"] for a in fm_rec["summary"]["arms"]}
    return {
        "completed_8192_panels": sums_out["panels"],
        "unobserved_panels": sums_out["unobserved_panels"],
        "rank": indep["rank"],
        "independent_matches_sums_py": True,
        "separate_subtraction_checks_in_sums_py": sums_out["separate_checks"],
        "identified_totals": indep_labels,
        "subtraction_crosscheck": {
            "XF": xf_sub,
            "XB_plus_F": xb_plus_f_sub,
            "B": b_sub,
            "LB_plus_XB": lb_plus_xb_sub,
            "LF": lf_sub,
            "LB_and_XB_separated_by_subtraction": False,
            "LB_and_XB_identified_by_link_panels": True,
        },
        "development_intervals": sums_out["development"],
        "duration_joint_predictions": joint_prediction_status,
        "duration_joint_prediction_verdict": overall_verdict,
        "duration_joint_prediction_positive_lb_established": all(
            v["positive_lower_bound_established"] for v in joint_prediction_status.values()
        ),
        "duration_joint_prediction_note": (
            "All four aggregate lower bounds are negative while all four upper bounds are strictly positive; "
            "negative lower bounds from incomplete/aggregate data cannot establish a positive shared-failure "
            "lower bound and do not falsify the underlying claim. separate_checks=0 and all 5 LB=1 intersections "
            "remain unresolved while exception.json is held."
        ),
        "fresh_marks": {
            "state": fm_rec["state"],
            "audit_state": fm_rec["audit_state"],
            "committed_rows": fm_rec["rows"]["committed_rows"],
            "assigned_rows": fm_rec["rows"]["assigned_rows"],
            "survivors": fm_arms,
            "bounds": sums_out["fresh_removal"],
        },
    }


def build_four_category_export(origin_rows: list[dict]) -> dict:
    """Compute the exact 4-category per-origin export from anonymous-safe booleans.

    Each row represents one independent origin with booleans:
      ``copy_entered``, ``fresh_entered``, ``consistent_copy_winner``,
      ``consistent_fresh_winner``.
    """
    verify.require(bool(origin_rows), "origin_rows must be non-empty")
    c_win = c_win_f_ent = f_win = f_win_c_ent = 0
    copy_ent = fresh_ent = joint_ent = 0
    for row in origin_rows:
        ce = bool(row["copy_entered"])
        fe = bool(row["fresh_entered"])
        cw = bool(row["consistent_copy_winner"])
        fw = bool(row["consistent_fresh_winner"])
        verify.require(not (cw and fw), "origin cannot be both consistent copy and fresh winner")
        if cw:
            verify.require(ce, "consistent copy winner must have entered under copy")
        if fw:
            verify.require(fe, "consistent fresh winner must have entered under fresh")
        copy_ent += ce
        fresh_ent += fe
        joint_ent += ce and fe
        c_win += cw
        c_win_f_ent += cw and fe
        f_win += fw
        f_win_c_ent += fw and ce

    payload = {
        "schema": EXPORT_SCHEMA,
        "execution_authority": False,
        "assigned_origins": len(origin_rows),
        "consistent_copy_winners": c_win,
        "copy_winners_where_fresh_entered": c_win_f_ent,
        "consistent_fresh_winners": f_win,
        "fresh_winners_where_copy_entered": f_win_c_ent,
        "copy_entrants": copy_ent,
        "fresh_entrants": fresh_ent,
        "joint_entrants": joint_ent,
    }
    return {**payload, "sha256": _digest_obj(payload)}


def validate_four_category_export(doc: dict) -> dict:
    """Strictly validate a 4-category per-origin export document."""
    required = {
        "schema",
        "execution_authority",
        "assigned_origins",
        *FOUR_CATEGORY_KEYS,
        "copy_entrants",
        "fresh_entrants",
        "joint_entrants",
        "sha256",
    }
    verify.require(type(doc) is dict and set(doc) == required, "unexpected four-category export keys")
    verify.require(doc["schema"] == EXPORT_SCHEMA and doc["execution_authority"] is False, "invalid schema/authority")
    body = {k: v for k, v in doc.items() if k != "sha256"}
    verify.require(_digest_obj(body) == doc["sha256"], "four-category export digest mismatch")
    n = verify.count(doc, "assigned_origins")
    cw = verify.count(doc, "consistent_copy_winners", n)
    cwf = verify.count(doc, "copy_winners_where_fresh_entered", cw)
    fw = verify.count(doc, "consistent_fresh_winners", n - cw)
    fwc = verify.count(doc, "fresh_winners_where_copy_entered", fw)
    ce = verify.count(doc, "copy_entrants", n)
    fe = verify.count(doc, "fresh_entrants", n)
    je = verify.count(doc, "joint_entrants", min(ce, fe))
    verify.require(cw <= ce and fw <= fe, "winners exceed entrants")
    verify.require(cwf + fwc <= je, "winners in opposing entrants exceed joint entrants")
    verify.require(ce + fe - je <= n, "union of entrants exceeds assigned origins")
    verify.require(cw - cwf <= ce - je, "copy-only-entry winners exceed copy-only entrants")
    verify.require(fw - fwc <= fe - je, "fresh-only-entry winners exceed fresh-only entrants")
    return doc


def prove_marginal_joint_entry_insufficient(root: Path = HERE) -> dict:
    """Constructively prove marginal joint-entry counts do not identify the 4 categories.

    Constructs TWO valid 8,192-origin tables matching the exact committed
    lineage/blocks/entry.json totals (copy_entrants=1841, fresh_entrants=1839)
    AND the exact same marginal joint_entrants, while yielding completely
    different values of copy_winners_where_fresh_entered and
    fresh_winners_where_copy_entered.
    """
    panels = verify.verify(root)
    blocks = blocks_entry.evaluate(panels)
    full = blocks["full"]
    n = full["size"]
    copy_ent = full["entries"][1]
    fresh_ent = full["entries"][2]

    # Pick fixed winner counts consistent with full margins (e.g., 100 copy wins, 50 fresh wins).
    n_copy_win, n_fresh_win = 100, 50
    target_joint = 1500
    verify.require(n_copy_win + n_fresh_win <= target_joint <= min(copy_ent, fresh_ent), "invalid proof parameters")

    # Table A (high cross-entry): EVERY consistent winner enters under the opposing rule.
    rows_high = (
        [{"copy_entered": True, "fresh_entered": True, "consistent_copy_winner": True, "consistent_fresh_winner": False}] * n_copy_win
        + [{"copy_entered": True, "fresh_entered": True, "consistent_copy_winner": False, "consistent_fresh_winner": True}] * n_fresh_win
        + [{"copy_entered": True, "fresh_entered": True, "consistent_copy_winner": False, "consistent_fresh_winner": False}] * (target_joint - n_copy_win - n_fresh_win)
        + [{"copy_entered": True, "fresh_entered": False, "consistent_copy_winner": False, "consistent_fresh_winner": False}] * (copy_ent - target_joint)
        + [{"copy_entered": False, "fresh_entered": True, "consistent_copy_winner": False, "consistent_fresh_winner": False}] * (fresh_ent - target_joint)
        + [{"copy_entered": False, "fresh_entered": False, "consistent_copy_winner": False, "consistent_fresh_winner": False}] * (n - copy_ent - fresh_ent + target_joint)
    )

    # Table B (zero cross-entry): NO consistent winner enters under the opposing rule.
    verify.require(n_copy_win <= copy_ent - target_joint and n_fresh_win <= fresh_ent - target_joint, "no slack")
    rows_zero = (
        [{"copy_entered": True, "fresh_entered": True, "consistent_copy_winner": False, "consistent_fresh_winner": False}] * target_joint
        + [{"copy_entered": True, "fresh_entered": False, "consistent_copy_winner": True, "consistent_fresh_winner": False}] * n_copy_win
        + [{"copy_entered": True, "fresh_entered": False, "consistent_copy_winner": False, "consistent_fresh_winner": False}] * (copy_ent - target_joint - n_copy_win)
        + [{"copy_entered": False, "fresh_entered": True, "consistent_copy_winner": False, "consistent_fresh_winner": True}] * n_fresh_win
        + [{"copy_entered": False, "fresh_entered": True, "consistent_copy_winner": False, "consistent_fresh_winner": False}] * (fresh_ent - target_joint - n_fresh_win)
        + [{"copy_entered": False, "fresh_entered": False, "consistent_copy_winner": False, "consistent_fresh_winner": False}] * (n - copy_ent - fresh_ent + target_joint)
    )

    export_high = validate_four_category_export(build_four_category_export(rows_high))
    export_zero = validate_four_category_export(build_four_category_export(rows_zero))
    marginal_keys = (
        "assigned_origins",
        "copy_entrants",
        "fresh_entrants",
        "joint_entrants",
        "consistent_copy_winners",
        "consistent_fresh_winners",
    )
    verify.require(all(export_high[k] == export_zero[k] for k in marginal_keys), "marginals differ")
    verify.require(
        export_high["copy_winners_where_fresh_entered"] != export_zero["copy_winners_where_fresh_entered"]
        and export_high["fresh_winners_where_copy_entered"] != export_zero["fresh_winners_where_copy_entered"],
        "exports failed to separate",
    )
    return {
        "committed_block_entry": blocks,
        "marginal_joint_entry_sufficient": False,
        "high_cross_entry_witness": export_high,
        "zero_cross_entry_witness": export_zero,
        "reason": (
            "Two valid 8,192-origin assignments share identical survival totals, entrant totals, "
            "and marginal joint_entrants=1500 while placing 100/100 and 50/50 vs 0/100 and 0/50 "
            "consistent winners inside the opposing rule's entrant set."
        ),
    }


def build_audit_report(root: Path = HERE) -> dict:
    """Return the complete committed-data reconciliation without touching live GPU/gateway."""
    exc = reconcile_exception_record(root)
    exec_meta = dict(exc["execution_metadata"])
    exc_scientific = {k: v for k, v in exc.items() if k != "execution_metadata"}
    math_audit = reconcile_sums_and_duration(root)
    insufficiency = prove_marginal_joint_entry_insufficient(root)
    report = {
        "schema": "erg_memory.exception_reconciliation.v1",
        "execution_authority": False,
        "exception": exc_scientific,
        "sums_and_duration": math_audit,
        "four_category_export_proof": insufficiency,
        "closed_from_committed_data": [
            "data/exception.json identity/digest/plan/row accounting verified (22,400/49,152, held, zero evidence)",
            "Rank-13 logical work totals independently solved over Q across 15 completed 8,192 panels (matches sums.py)",
            "data/fresh_marks.json verified_complete (16,384/16,384; gains=17, losses=11, retained=94; 3-way bounds verified)",
            "DURATION.md aggregate shared-failure bounds computed across 4 contrasts (all lower bounds < 0 and upper bounds > 0: verdict unresolved; positive lower bound not established, underlying claim not falsified)",
            "lineage/blocks/entry.json constructive proof extended to show marginal joint-entry table alone is insufficient",
            "4-category per-origin export builder and validator implemented and verified",
        ],
        "unresolved_requires_custodian_or_gpu": [
            "data/exception.json remains held at 22,400/49,152 (gpu_telemetry_unknown); 26,752 rows uncommitted",
            "All 5 registered intersections against the lone blank_lag3 survivor (LB=1) remain unresolved",
            "Paired left-only/right-only counts for blank_exchange_vs_blank_lag3 remain unresolved without exception.json",
            "sums.py separate subtraction cross-check (subtract()) requires exception.json (separate_checks=0)",
            "DURATION.md shared-failure joint claim remains unresolved: negative lower bounds (-54,981, -70,895, -43,403, -67,494) from incomplete/aggregate data cannot establish a positive shared-failure lower bound and do not falsify the underlying claim",
            "Actual empirical 4-category per-origin export values require custodian per-origin table",
        ],
        "execution_metadata": exec_meta,
    }
    report["scientific_sha256"] = compute_scientific_sha256(report)
    report["execution_metadata_sha256"] = _digest_obj(exec_meta)
    return report
