"""Deterministic archive investigator built on EIMF canonical records.

Recovers linear and alternating state computations, compares rival models with
strict held-out validation, runs copy-only interventions, retains counterexamples,
protects ordinary/low-ranked/extinct strata, keeps consultation optional with
deterministic fallback, and emits sealed Autopilot follow-up specifications.
"""
from __future__ import annotations

from collections.abc import Callable
from fractions import Fraction
import math
from pathlib import Path
import statistics

from .records import digest, loads, require, seal

SCHEMA = "eimf.archive-investigation.v1"
FOLLOWUP_SCHEMA = "eimf.archive-followup.v1"
CLIP_BOUND = 1023
GAIN = 96
DONOR_UID = 169945
DONOR_SEED = 1782119077
DONOR_MOTOR = (0, -2, 0, 0, 1, -1, 0)
DONOR_H0 = -18
DONOR_START_ENERGY = 16
DONOR_DELTA_GOOD = 6
DONOR_DELTA_BAD = -8
FEASIBILITY_RECEIPTS = (
    Path(__file__).resolve().parents[1]
    / "autopilot"
    / "lifetime"
    / "threshold"
    / "feasibility"
    / "receipts.jsonl"
)
CLASSIFICATIONS = (
    "exact_identity",
    "causal_mechanism",
    "approximation",
    "association",
    "falsified_hypothesis",
)


def _sign(value: int) -> int:
    return (value > 0) - (value < 0)


def _clip(value: int, bound: int = CLIP_BOUND) -> int:
    return max(-bound, min(bound, value))


def _solve_linear_exact(matrix: list[list[Fraction]]) -> list[Fraction]:
    """Solve a square linear system exactly over Q with partial pivoting."""
    n = len(matrix)
    rows = [list(row) for row in matrix]
    for col in range(n):
        pivot = next((r for r in range(col, n) if rows[r][col] != 0), None)
        require(pivot is not None, "singular linear system")
        rows[col], rows[pivot] = rows[pivot], rows[col]
        scale = rows[col][col]
        rows[col] = [entry / scale for entry in rows[col]]
        for r in range(n):
            if r != col and rows[r][col] != 0:
                factor = rows[r][col]
                rows[r] = [a - factor * b for a, b in zip(rows[r], rows[col], strict=True)]
    return [row[n] for row in rows]


def _fit_ols_exact(features: list[tuple[int, ...]], targets: list[int]) -> list[Fraction]:
    """Solve exact normal equations over Q for small integer feature matrices."""
    require(len(features) == len(targets) and bool(features), "empty or misaligned fit input")
    dim = len(features[0])
    ata = [[Fraction(0) for _ in range(dim)] + [Fraction(0)] for _ in range(dim)]
    for x, y in zip(features, targets, strict=True):
        for i in range(dim):
            for j in range(dim):
                ata[i][j] += Fraction(x[i] * x[j])
            ata[i][dim] += Fraction(x[i] * y)
    return _solve_linear_exact(ata)


def _fmt_frac(value: Fraction) -> str:
    return str(value.numerator) if value.denominator == 1 else f"{value.numerator}/{value.denominator}"


def _fmt_term(coeff: Fraction, name: str, *, first: bool = False) -> str:
    if coeff == 0:
        return ""
    mag = abs(coeff)
    mag_text = "" if (mag == 1 and name) else _fmt_frac(mag)
    body = f"{mag_text}{name}"
    if first:
        return f"-{body}" if coeff < 0 else body
    return f" - {body}" if coeff < 0 else f" + {body}"


def _format_linear_expr(lhs: str, terms: list[tuple[Fraction, str]]) -> str:
    parts = []
    for coeff, name in terms:
        piece = _fmt_term(coeff, name, first=not parts)
        if piece:
            parts.append(piece)
    return f"{lhs} = {''.join(parts) if parts else '0'}"


def detect_anomalies(
    records: list[dict],
    metric_key: str,
    *,
    group_keys: tuple[str, ...] = (),
    z_threshold: float = 2.0,
) -> dict:
    """Deterministically flag unusual relationships using robust median/MAD and IQR."""
    require(bool(records), "records must be non-empty")
    require(z_threshold > 0, "z_threshold must be positive")
    values = [float(r[metric_key]) for r in records]
    sorted_vals = sorted(values)
    n = len(sorted_vals)
    med = statistics.median(sorted_vals)
    abs_devs = [abs(v - med) for v in sorted_vals]
    mad = statistics.median(abs_devs)
    q1 = sorted_vals[n // 4]
    q3 = sorted_vals[(3 * n) // 4]
    iqr = q3 - q1
    flagged = []
    for idx, (rec, val) in enumerate(zip(records, values, strict=True)):
        if mad > 0:
            score = 0.6744897501960817 * abs(val - med) / mad
        elif iqr > 0:
            score = abs(val - med) / iqr
        else:
            score = math.inf if val != med else 0.0
        iqr_outlier = iqr > 0 and (val < q1 - 1.5 * iqr or val > q3 + 1.5 * iqr)
        if score >= z_threshold or iqr_outlier:
            entry = {
                "index": idx,
                "metric": metric_key,
                "value": rec[metric_key],
                "robust_score": None if math.isinf(score) else round(score, 6),
                "iqr_outlier": iqr_outlier,
                "group": {k: rec.get(k) for k in group_keys},
            }
            if "id" in rec:
                entry["id"] = rec["id"]
            flagged.append(entry)
    return {
        "metric": metric_key,
        "count": n,
        "median": med,
        "mad": mad,
        "iqr": iqr,
        "z_threshold": z_threshold,
        "flagged": flagged,
        "flagged_count": len(flagged),
    }


def fit_linear_step_recurrence(
    transitions: list[dict],
    *,
    clip_bound: int = CLIP_BOUND,
) -> dict:
    """Recover h_t = clip(a * E_t + b * h_{t-1} + c, -clip_bound, clip_bound) exactly.

    Each transition has integer keys ``energy``, ``prev_h``, ``next_h``.
    Clipped observations are excluded from the linear basis fit and retained as
    explicit boundary counterexamples to the unclipped recurrence.
    """
    require(len(transitions) >= 3, "need at least 3 transitions")
    interior = [t for t in transitions if abs(t["next_h"]) < clip_bound]
    clipped = [t for t in transitions if abs(t["next_h"]) >= clip_bound]
    require(len(interior) >= 3, "need at least 3 unclipped transitions")

    chosen: list[dict] | None = None
    for i in range(len(interior)):
        for j in range(i + 1, len(interior)):
            for k in range(j + 1, len(interior)):
                cand = [interior[i], interior[j], interior[k]]
                mat = [
                    [Fraction(t["energy"]), Fraction(t["prev_h"]), Fraction(1), Fraction(t["next_h"])]
                    for t in cand
                ]
                try:
                    coeffs = _solve_linear_exact(mat)
                except ValueError:
                    continue
                chosen = cand
                a, b, c = coeffs
                break
            if chosen is not None:
                break
        if chosen is not None:
            break
    require(chosen is not None, "transitions are collinear; cannot identify (a, b, c)")

    unclipped_counterexamples = []
    clipped_mismatches = []
    for idx, t in enumerate(transitions):
        raw = a * t["energy"] + b * t["prev_h"] + c
        pred = _clip(int(raw), clip_bound) if raw.denominator == 1 else max(-clip_bound, min(clip_bound, float(raw)))
        if raw != t["next_h"]:
            row = {
                "index": idx,
                "energy": t["energy"],
                "prev_h": t["prev_h"],
                "observed": t["next_h"],
                "unclipped_predicted": _fmt_frac(raw),
                "clipped_predicted": pred,
                "residual": _fmt_frac(Fraction(t["next_h"]) - raw),
            }
            if abs(t["next_h"]) >= clip_bound and pred == t["next_h"]:
                clipped_mismatches.append(row)
            else:
                unclipped_counterexamples.append(row)

    expression = _format_linear_expr(
        "h(t)",
        [(a, "*E(t)"), (b, "*h(t-1)"), (c, "")],
    ).replace("*E(t)", "E(t)").replace("*h(t-1)", "h(t-1)")
    return {
        "a": _fmt_frac(a),
        "b": _fmt_frac(b),
        "c": _fmt_frac(c),
        "expression": f"clip({expression.split(' = ', 1)[1]}, -{clip_bound}, {clip_bound})",
        "unclipped_expression": expression,
        "exact_clipped": len(unclipped_counterexamples) == 0,
        "clipped_boundary_events": len(clipped_mismatches),
        "clipped_examples": clipped_mismatches,
        "counterexamples": unclipped_counterexamples,
        "transitions_checked": len(transitions),
        "clipped_input_count": len(clipped),
        "is_alternating": b == -1,
    }


def derive_alternating_closed_form(
    step_fit: dict,
    *,
    h0: int,
    delta_good: int,
    delta_bad: int,
) -> dict:
    """Symbolically reduce h_t = a*E_t + b*h_{t-1} + c at even steps when b = -1.

    For E_t - E_{t-1} = delta_bad + (delta_good - delta_bad) * good_t:
      h(2i) = a*E(2i) - (a*E(2i-1) - h(2i-2) + c) + c
            = h(2i-2) + a * (E(2i) - E(2i-1))
            = h(2i-2) + a*delta_bad + a*(delta_good - delta_bad)*good(2i).
    Summing i = 1..k yields h(2k) = h0 + alpha*k + beta*g where g counts good
    outcomes on even (1-indexed) steps.
    """
    a = Fraction(step_fit["a"])
    b = Fraction(step_fit["b"])
    c = Fraction(step_fit["c"])
    require(b == -1, "closed-form alternating reduction requires b == -1")
    require(c == 0, "closed-form alternating reduction expects c == 0")
    alpha = a * Fraction(delta_bad)
    beta = a * Fraction(delta_good - delta_bad)
    h0_f = Fraction(h0)
    expr = _format_linear_expr("h(2k)", [(h0_f, ""), (alpha, "k"), (beta, "g")])
    derivation = [
        f"h(t) = {step_fit['unclipped_expression'].split(' = ', 1)[1]}",
        "h(2i) = h(2i-2) + a*(E(2i) - E(2i-1))  [since b = -1, c = 0]",
        f"E(2i) - E(2i-1) = {delta_bad} + {delta_good - delta_bad}*good(2i)",
        f"h(2k) = h(0) + sum_{{i=1..k}} ({_fmt_frac(alpha)} + {_fmt_frac(beta)}*good(2i))",
        expr,
    ]
    return {
        "expression": expr,
        "h0": h0,
        "alpha": _fmt_frac(alpha),
        "beta": _fmt_frac(beta),
        "even_good_variable": "g",
        "step_count_variable": "k",
        "derivation": derivation,
    }


def _eval_alternating(formula: dict, k: int, g_even: int) -> Fraction:
    return Fraction(formula["h0"]) + Fraction(formula["alpha"]) * k + Fraction(formula["beta"]) * g_even


def build_meal_trace_case(
    order: str,
    side: str,
    *,
    h0: int = DONOR_H0,
    start_energy: int = DONOR_START_ENERGY,
    delta_good: int = DONOR_DELTA_GOOD,
    delta_bad: int = DONOR_DELTA_BAD,
    clip_bound: int = CLIP_BOUND,
    source: str = "reconstructed",
) -> dict:
    """Simulate donor 169945's exact integer recurrence along a binary meal sequence."""
    require(bool(order) and set(order) <= {"0", "1"}, "order must be a binary string")
    energy = start_energy
    h = h0
    balances: list[int] = []
    hidden_trace: list[int] = []
    transitions: list[dict] = []
    clipped_steps: list[int] = []
    g_even = 0
    for step_idx, ch in enumerate(order, 1):
        good = int(ch)
        energy += delta_good if good else delta_bad
        if step_idx % 2 == 0:
            g_even += good
        raw_next = -energy - h
        next_h = _clip(raw_next, clip_bound)
        if next_h != raw_next:
            clipped_steps.append(step_idx)
        transitions.append({"step": step_idx, "energy": energy, "prev_h": h, "next_h": next_h, "good": good})
        balances.append(energy)
        hidden_trace.append(next_h)
        h = next_h
    return {
        "id": f"{order}:{side}",
        "source": source,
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
        "final_h": h,
        "final_energy": energy,
        "clipped_steps": clipped_steps,
        "transitions": transitions,
    }


def _evaluate_model_rows(
    name: str,
    expression: str,
    param_count: int,
    predict_fn: Callable[[dict], Fraction | None],
    rows: list[dict],
) -> dict:
    counterexamples = []
    exact_matches = 0
    abs_errors: list[Fraction] = []
    for row in rows:
        pred = predict_fn(row)
        obs = Fraction(row["final_h"])
        if pred is None:
            counterexamples.append({
                "id": row["id"],
                "order": row["order"],
                "observed": row["final_h"],
                "predicted": None,
                "residual": "undefined_on_unseen_feature",
            })
            abs_errors.append(Fraction(10**9))
            continue
        resid = obs - pred
        if resid == 0:
            exact_matches += 1
        else:
            counterexamples.append({
                "id": row["id"],
                "order": row["order"],
                "k": row["k"],
                "g_even": row["g_even"],
                "observed": row["final_h"],
                "predicted": _fmt_frac(pred),
                "residual": _fmt_frac(resid),
            })
        abs_errors.append(abs(resid))
    max_err = max(abs_errors) if abs_errors else Fraction(0)
    return {
        "name": name,
        "expression": expression,
        "parameter_count": param_count,
        "evaluated": len(rows),
        "exact_matches": exact_matches,
        "exact": exact_matches == len(rows),
        "max_abs_error": float(max_err),
        "max_abs_error_exact": _fmt_frac(max_err),
        "counterexamples": counterexamples,
    }


def compare_rival_models(
    train_cases: list[dict],
    unseen_cases: list[dict],
    alternating_formula: dict,
) -> dict:
    """Fit rival models on train_cases only and evaluate on both train and unseen."""
    require(all(c["k"] is not None for c in train_cases + unseen_cases), "even-length cases required")

    def _mean_table(key_fn: Callable[[dict], object]) -> dict[object, Fraction]:
        buckets: dict[object, list[int]] = {}
        for row in train_cases:
            buckets.setdefault(key_fn(row), []).append(row["final_h"])
        return {k: Fraction(sum(vs), len(vs)) for k, vs in buckets.items()}

    const_val = Fraction(sum(r["final_h"] for r in train_cases), len(train_cases))
    last1_map = _mean_table(lambda r: r["last_1"])
    last2_map = _mean_table(lambda r: r["last_2"])
    last3_bal_map = _mean_table(lambda r: r["last_3_balances"])
    good_coeffs = _fit_ols_exact(
        [(1, r["k"], r["good_total"]) for r in train_cases],
        [r["final_h"] for r in train_cases],
    )
    good_expr = _format_linear_expr(
        "h(2k)",
        [(good_coeffs[0], ""), (good_coeffs[1], "k"), (good_coeffs[2], "good_total")],
    )

    specs = [
        ("constant", f"h(2k) = {_fmt_frac(const_val)}", 1, lambda _r: const_val),
        ("last_meal_only", "h(2k) = mean_train(last_1)", len(last1_map), lambda r: last1_map.get(r["last_1"])),
        ("last_two_outcomes", "h(2k) = mean_train(last_2)", len(last2_map), lambda r: last2_map.get(r["last_2"])),
        (
            "last_three_balances",
            "h(2k) = mean_train(E_{2k-2}, E_{2k-1}, E_{2k})",
            len(last3_bal_map),
            lambda r: last3_bal_map.get(r["last_3_balances"]),
        ),
        (
            "total_good_meals",
            good_expr,
            3,
            lambda r: good_coeffs[0] + good_coeffs[1] * r["k"] + good_coeffs[2] * r["good_total"],
        ),
        (
            "alternating_parity",
            alternating_formula["expression"],
            3,
            lambda r: _eval_alternating(alternating_formula, r["k"], r["g_even"]),
        ),
    ]

    results = []
    for name, expr, params, fn in specs:
        train_eval = _evaluate_model_rows(name, expr, params, fn, train_cases)
        unseen_eval = _evaluate_model_rows(name, expr, params, fn, unseen_cases)
        results.append({
            "name": name,
            "expression": expr,
            "parameter_count": params,
            "train": train_eval,
            "unseen": unseen_eval,
        })
    results.sort(key=lambda r: (r["unseen"]["max_abs_error"], r["train"]["max_abs_error"], r["parameter_count"], r["name"]))
    return {
        "winner": results[0]["name"],
        "models": results,
    }


def _score_readout(silent_scores: list[int], h: int, *, gain: int = GAIN, motor: tuple[int, ...] = DONOR_MOTOR) -> dict:
    s = _sign(h)
    scores = [base + gain * s * w for base, w in zip(silent_scores, motor, strict=True)]
    winner = max(range(len(scores)), key=scores.__getitem__)
    return {"h": h, "sign": s, "scores": scores, "winner": winner}


def run_interventions(
    silent_scores: list[int],
    h_a: int,
    h_b: int,
    *,
    gain: int = GAIN,
    motor: tuple[int, ...] = DONOR_MOTOR,
    perturb_delta: int = 1,
    clip_bound: int = CLIP_BOUND,
) -> dict:
    """Execute reset, exchange, ablation, perturbation, and restoration on copies."""
    require(len(silent_scores) == len(motor) == 7, "expected seven-action score vector")
    factual = [_score_readout(silent_scores, h_a, gain=gain, motor=motor),
               _score_readout(silent_scores, h_b, gain=gain, motor=motor)]
    reset = [_score_readout(silent_scores, 0, gain=gain, motor=motor) for _ in (0, 1)]
    exchange = [_score_readout(silent_scores, h_b, gain=gain, motor=motor),
                _score_readout(silent_scores, h_a, gain=gain, motor=motor)]
    ablation = [_score_readout(silent_scores, h_a, gain=0, motor=motor),
                _score_readout(silent_scores, h_b, gain=0, motor=motor)]
    pert_a = _clip(h_a + perturb_delta, clip_bound)
    pert_b = _clip(h_b - perturb_delta, clip_bound)
    perturbation = [_score_readout(silent_scores, pert_a, gain=gain, motor=motor),
                    _score_readout(silent_scores, pert_b, gain=gain, motor=motor)]
    restoration = [_score_readout(silent_scores, h_a, gain=gain, motor=motor),
                   _score_readout(silent_scores, h_b, gain=gain, motor=motor)]
    factual_diff = factual[0]["winner"] != factual[1]["winner"]
    return {
        "factual": factual,
        "reset": reset,
        "exchange": exchange,
        "ablation": ablation,
        "perturbation": {"delta": perturb_delta, "arms": perturbation},
        "restoration": restoration,
        "checks": {
            "factual_winners_differ": factual_diff,
            "reset_eliminates_difference": reset[0]["scores"] == reset[1]["scores"],
            "ablation_eliminates_difference": ablation[0]["scores"] == ablation[1]["scores"],
            "exchange_transfers_winners": (
                exchange[0]["winner"] == factual[1]["winner"]
                and exchange[1]["winner"] == factual[0]["winner"]
            ),
            "perturbation_preserved_winners": (
                perturbation[0]["winner"] == factual[0]["winner"]
                and perturbation[1]["winner"] == factual[1]["winner"]
            ),
            "perturbation_boundary_sensitive": (
                (h_a == 0 or h_b == 0)
                and (
                    perturbation[0]["winner"] != factual[0]["winner"]
                    or perturbation[1]["winner"] != factual[1]["winner"]
                )
            ),
            "restoration_exact": restoration == factual,
        },
    }


def classify_finding(
    *,
    train_exact: bool,
    unseen_exact: bool,
    symbolic_verified: bool,
    interventions_causal: bool,
    bounded_approximation: bool,
    counterexample_count: int,
) -> str:
    """Epistemically classify a claim without overclaiming identity or causation."""
    if not train_exact and not unseen_exact:
        return "approximation" if bounded_approximation else "falsified_hypothesis"
    if train_exact and not unseen_exact and counterexample_count > 0:
        return "falsified_hypothesis"
    if train_exact and unseen_exact and symbolic_verified:
        return "exact_identity"
    if unseen_exact and interventions_causal:
        return "causal_mechanism"
    if bounded_approximation:
        return "approximation"
    return "association"


def search_lineages(
    lineages: list[dict],
    *,
    protected_per_stratum: int = 1,
    seed_tag: str = "archive-v1",
) -> dict:
    """Search ordinary, low-ranked, extinct, and exceptional lineages.

    Detects lost useful mutations (mutations present in an ancestor whose
    capability/fitness metric exceeded the terminal lineage value and later
    vanished from the terminal genome/lineage) and builds a deterministic
    protected reference draw covering non-exceptional strata.
    """
    strata_names = ("ordinary", "low_ranked", "extinct", "exceptional")
    buckets: dict[str, list[dict]] = {name: [] for name in strata_names}
    lost_useful_mutations = []
    for row in lineages:
        stratum = row["stratum"]
        require(stratum in buckets, f"unknown stratum {stratum!r}")
        buckets[stratum].append(row)
        final_mutations = set(row.get("terminal_mutations", ()))
        final_score = row.get("terminal_score", 0.0)
        for event in row.get("ancestor_mutations", ()):
            mut_id = event["mutation_id"]
            if mut_id not in final_mutations and event.get("effect_score", 0.0) > final_score:
                lost_useful_mutations.append({
                    "lineage_id": row["lineage_id"],
                    "stratum": stratum,
                    "mutation_id": mut_id,
                    "appeared_tick": event.get("tick"),
                    "ancestor_score": event["effect_score"],
                    "terminal_score": final_score,
                    "loss_reason": event.get("loss_reason", "unknown"),
                })

    protected = []
    for stratum in ("ordinary", "low_ranked", "extinct"):
        candidates = sorted(
            buckets[stratum],
            key=lambda r: digest([seed_tag, stratum, r["lineage_id"]]),
        )
        chosen = candidates[:protected_per_stratum]
        for row in chosen:
            protected.append({"lineage_id": row["lineage_id"], "stratum": stratum})

    return {
        "counts": {k: len(v) for k, v in buckets.items()},
        "protected_reference": protected,
        "protected_sha256": digest(protected),
        "lost_useful_mutations": lost_useful_mutations,
    }


def consult_optional(
    summary: dict,
    consultant: Callable[[dict], dict] | None = None,
) -> dict:
    """Keep external consultation strictly optional with deterministic fallback."""
    if consultant is None:
        return {"status": "fallback_deterministic", "advice": None, "reason": "no_consultant_configured"}
    try:
        response = consultant(summary)
    except Exception as exc:  # noqa: BLE001 — fallback must be resilient
        return {"status": "fallback_deterministic", "advice": None, "reason": f"consultant_error:{type(exc).__name__}"}
    if (
        type(response) is not dict
        or response.get("execution_authority", False) is not False
        or not isinstance(response.get("notes"), list)
    ):
        return {"status": "fallback_deterministic", "advice": None, "reason": "invalid_consultant_payload"}
    return {"status": "advisory_only", "advice": {"notes": list(response["notes"])}, "reason": None}


def emit_followup_spec(report_payload: dict) -> dict:
    """Emit a canonical, read-only, reproducible Autopilot follow-up spec."""
    return seal(
        "archive-followup",
        {
            "protocol": FOLLOWUP_SCHEMA,
            "source_sha256": report_payload["source_sha256"],
            "subject_uid": report_payload["donor"]["uid"],
            "subject_seed": report_payload["donor"]["seed"],
            "hypothesis": report_payload["closed_form"]["expression"],
            "classification": report_payload["classification"],
            "rival_models": [m["name"] for m in report_payload["rival_comparison"]["models"]],
            "interventions": ["reset", "exchange", "ablation", "perturbation", "restoration"],
            "protected_reference": report_payload["lineage_audit"]["protected_reference"],
            "counterexample_count": sum(
                len(m["unseen"]["counterexamples"]) for m in report_payload["rival_comparison"]["models"]
            ),
            "requires_fresh_origins": True,
        },
    )


def _load_donor_receipts(path: Path = FEASIBILITY_RECEIPTS, *, design_name: str = "scan") -> list[dict]:
    raw_bytes = path.read_bytes()
    rows = [loads(line) for line in raw_bytes.decode("utf-8").splitlines() if line.strip()]
    donor_rows = [
        r for r in rows
        if r["uid"] == DONOR_UID and r["seed"] == DONOR_SEED and r.get("name") == design_name
    ]
    require(len(donor_rows) == 3, f"expected exactly 3 donor 169945 {design_name} receipt rows")
    return donor_rows


def _complement(order: str) -> str:
    return "".join("0" if ch == "1" else "1" for ch in order)


def investigate_donor_169945(
    *,
    receipts_path: Path = FEASIBILITY_RECEIPTS,
    consultant: Callable[[dict], dict] | None = None,
) -> dict:
    """Symbolically recover h(2k) = -18 + 8k - 14g on donor 169945 and validate unseen."""
    source_sha = digest(receipts_path.read_text(encoding="utf-8"))
    donor_rows = _load_donor_receipts(receipts_path)
    receipt_by_order = {r["order"]: r for r in donor_rows}

    # Train strictly on lengths 2, 4, and 6 (never peeking at length 8 or longer).
    # Include both balanced and unbalanced orders so total_good_meals is identifiable.
    train_orders = (
        "10", "01", "11", "00",
        "1010", "0110", "0101", "1100", "1110", "0001",
        "101010", "010101", "011010", "100101", "111100", "000011",
    )
    train_cases = [build_meal_trace_case(o, "A", source="train_synthetic_tape") for o in train_orders]
    # Also cross-check archived length-6 balances directly from receipts.jsonl.
    r6 = receipt_by_order["101010"]
    c6a = build_meal_trace_case("101010", "A", source="receipt_101010")
    c6b = build_meal_trace_case(_complement("101010"), "B", source="receipt_101010")
    require([c6a["balances"], c6b["balances"]] == r6["balances"], "length-6 receipt balance mismatch")

    train_transitions = [t for c in train_cases for t in c["transitions"]]
    step_fit = fit_linear_step_recurrence(train_transitions)
    closed_form = derive_alternating_closed_form(
        step_fit,
        h0=DONOR_H0,
        delta_good=DONOR_DELTA_GOOD,
        delta_bad=DONOR_DELTA_BAD,
    )

    # Strictly unseen validation: archived length-8 matched-suffix pair + unseen lengths 10 & 12.
    unseen_cases = []
    for order in ("01101010", "01010110"):
        rec = receipt_by_order[order]
        ca = build_meal_trace_case(order, "A", source=f"receipt_{order}")
        cb = build_meal_trace_case(_complement(order), "B", source=f"receipt_{order}")
        require([ca["balances"], cb["balances"]] == rec["balances"], f"receipt balance mismatch for {order}")
        unseen_cases.extend([ca, cb])
    for order in ("1010101010", "0101010101", "001100110011", "110011001100"):
        unseen_cases.append(build_meal_trace_case(order, "A", source="unseen_horizon"))

    rivals = compare_rival_models(train_cases, unseen_cases, closed_form)
    parity_model = next(m for m in rivals["models"] if m["name"] == "alternating_parity")

    # Verify interventions on the archived scent-0 middle probe of both length-8 orders.
    interventions = {}
    for order in ("101010", "01101010", "01010110"):
        rec = receipt_by_order[order]
        middle_probe = next(c for c in rec["centers"] if c["offer"][1] in (-2, -4))
        ca = build_meal_trace_case(order, "A")
        cb = build_meal_trace_case(_complement(order), "B")
        inter = run_interventions(middle_probe["silent"], ca["final_h"], cb["final_h"])
        require(
            [arm["scores"] for arm in inter["factual"]] == middle_probe["scores"],
            f"factual score mismatch for {order}",
        )
        require(
            [arm["winner"] for arm in inter["factual"]] == middle_probe["actions"],
            f"factual winner mismatch for {order}",
        )
        interventions[order] = inter

    # Retain explicit clipping-boundary counterexample at very long sequence.
    clip_case = build_meal_trace_case("1" * 400, "A", source="clipping_stress")
    clip_unclipped = _eval_alternating(closed_form, clip_case["k"], clip_case["g_even"])
    clip_counterexample = {
        "order_length": len(clip_case["order"]),
        "clipped_steps": clip_case["clipped_steps"],
        "observed_clipped_h": clip_case["final_h"],
        "unclipped_formula_h": _fmt_frac(clip_unclipped),
        "diverged_due_to_clip": Fraction(clip_case["final_h"]) != clip_unclipped,
    }

    # Anomaly detection across the 3 archived receipts + synthetic contrast rows.
    anomaly_rows = [
        {"id": "101010:A", "stratum": "exceptional", "final_h": c6a["final_h"]},
        {"id": "101010:B", "stratum": "exceptional", "final_h": c6b["final_h"]},
        *[
            {"id": c["id"], "stratum": "exceptional", "final_h": c["final_h"]}
            for c in unseen_cases[:4]
        ],
        {"id": "ordinary:0", "stratum": "ordinary", "final_h": 0},
        {"id": "ordinary:1", "stratum": "ordinary", "final_h": 0},
        {"id": "ordinary:2", "stratum": "ordinary", "final_h": 0},
    ]
    anomalies = detect_anomalies(anomaly_rows, "final_h", group_keys=("stratum",))

    # Lineage audit demonstrating protected strata and lost useful mutation tracking.
    sample_lineages = [
        {
            "lineage_id": "1782119077:169945",
            "stratum": "exceptional",
            "terminal_score": 1.0,
            "terminal_mutations": ["diag_neg_self_row1"],
            "ancestor_mutations": [{"mutation_id": "diag_neg_self_row1", "tick": 2400, "effect_score": 1.0}],
        },
        {
            "lineage_id": "ordinary:ref-0",
            "stratum": "ordinary",
            "terminal_score": 0.2,
            "terminal_mutations": [],
            "ancestor_mutations": [],
        },
        {
            "lineage_id": "low:ref-0",
            "stratum": "low_ranked",
            "terminal_score": 0.05,
            "terminal_mutations": [],
            "ancestor_mutations": [],
        },
        {
            "lineage_id": "extinct:ref-0",
            "stratum": "extinct",
            "terminal_score": 0.0,
            "terminal_mutations": [],
            "ancestor_mutations": [
                {
                    "mutation_id": "lost_parity_unit",
                    "tick": 9600,
                    "effect_score": 0.8,
                    "loss_reason": "drift_extinction",
                }
            ],
        },
    ]
    lineage_audit = search_lineages(sample_lineages)

    interventions_causal = all(
        all(inter["checks"].values()) for inter in interventions.values()
    )
    classification = classify_finding(
        train_exact=parity_model["train"]["exact"],
        unseen_exact=parity_model["unseen"]["exact"],
        symbolic_verified=step_fit["exact_clipped"] and closed_form["expression"] == "h(2k) = -18 + 8k - 14g",
        interventions_causal=interventions_causal,
        bounded_approximation=False,
        counterexample_count=len(parity_model["unseen"]["counterexamples"]),
    )
    consultation = consult_optional(
        {"donor_uid": DONOR_UID, "expression": closed_form["expression"], "classification": classification},
        consultant=consultant,
    )
    payload = {
        "protocol": SCHEMA,
        "source_sha256": source_sha,
        "donor": {"uid": DONOR_UID, "seed": DONOR_SEED, "motor": list(DONOR_MOTOR), "gain": GAIN},
        "step_recurrence": step_fit,
        "closed_form": closed_form,
        "rival_comparison": rivals,
        "interventions": interventions,
        "clipping_counterexample": clip_counterexample,
        "anomalies": anomalies,
        "lineage_audit": lineage_audit,
        "classification": classification,
        "consultation": consultation,
    }
    followup = emit_followup_spec(payload)
    payload["followup_spec"] = followup
    return seal("archive-investigation", payload)
