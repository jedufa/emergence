"""Conditional assessments of externally registered, bounded origin contrasts.

Checksums bind the supplied records. Authenticity, protocol adequacy and actual
independence still require external review. No simulator or archive imports.
"""
from collections import Counter
from decimal import Context, Decimal, ROUND_CEILING, localcontext
from fractions import Fraction
from itertools import combinations
import math
import re
import sys

from .records import integer, record, require, unseal


_INTEGRITY = ("provenance", "branch_identity", "integrity")
_COMMON = ("route_supported", "accessible", "adequate_exposure", "independent_origins")
_CONFIRM = ("preregistered", "untouched", "fresh_schedules", "fixed_horizon", "sensitive")
CHECKS = _INTEGRITY + _COMMON + _CONFIRM
MODES = ("discovery", "characterization", "confirmation")


def _number(x):
    require(type(x) in (float, int) and abs(x) <= sys.float_info.max, "expected a finite number")
    return Fraction(str(x))


def _out(x, direction):
    """Round toward the outside of an interval, including in serialized form."""
    f = float(x)
    if direction * (_number(f) - x) < 0:
        return math.nextafter(f, math.inf if direction > 0 else -math.inf)
    return f


def _critical(m, n):
    # alpha = 1/20, beta = 1/10. ln and sqrt round to nearest regardless
    # of context, so move each result up one decimal unit before reuse.
    with localcontext(Context(prec=60, rounding=ROUND_CEILING)):
        a = Decimal(40*m).ln().next_plus()
        b = Decimal(10*m).ln().next_plus()
        radius = (a / (2*n)).sqrt().next_plus()
        factor = a.sqrt().next_plus() + b.sqrt().next_plus()
        scale = factor * factor / 2
        return Fraction(radius), Fraction(scale)


def plan(endpoints, gap):
    """Paired rate differences, one independent observation per origin."""
    integer(endpoints, 1, 2**63-1)
    d = _number(gap)
    require(0 < d <= 2, "gap must be positive and possible in [-1, 1]")
    _, scale = _critical(endpoints, 1)
    required = math.ceil(scale * 4 / d**2)
    radius, _ = _critical(endpoints, required)
    return dict(schema="eimf.evidence-plan-size.v1", endpoints=endpoints, gap=gap,
                range=[-1, 1], alpha=0.05, power=0.90, required_origins=required,
                radius=_out(2*radius, 1), execution_authority=False,
                assumption="Complete independent origins per endpoint at the specified gap above target.")


def _name(x):
    require(type(x) is str and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._:/-]*", x),
            "expected a nonempty identifier")
    return x


def _names(xs):
    require(type(xs) is list and xs, "expected a nonempty ID list")
    ids = {_name(x) for x in xs}
    require(len(ids) == len(xs), "duplicate ID")
    return ids


def _same_keys(data, keys):
    require(type(data) is dict and data.keys() == set(keys), "missing or unexpected keys")


def _registry(raw):
    spec = unseal(raw, "evidence-plan")
    record(spec, "scope route capability protocol_sha256 controls endpoints")
    for k in ("scope", "route", "capability"):
        _name(spec[k])
    require(re.fullmatch(r"[0-9a-f]{64}", _name(spec["protocol_sha256"])), "protocol digest")
    _names(spec["controls"])
    endpoints = spec["endpoints"]
    require(type(endpoints) is dict and endpoints, "empty endpoint registry")
    for k, item in endpoints.items():
        _name(k)
        record(item, "range threshold gap")
        require(type(item["range"]) is list and len(item["range"]) == 2, "endpoint range")
        lo, hi = map(_number, item["range"])
        target, gap = _number(item["threshold"]), _number(item["gap"])
        require(lo <= target < target + gap <= hi, "unattainable threshold or design alternative")
    return spec


def _study(raw, plan_sha, spec):
    data = unseal(raw, "evidence-study")
    record(data, "assignment checks controls rows")
    assignment = unseal(data["assignment"], "evidence-assignment")
    fields = "id mode plan_sha256 origins schedules"
    if type(assignment) is dict and "tick" in assignment:
        integer(assignment["tick"], 0, 2**64-1)
        fields += " tick"
    record(assignment, fields)
    _name(assignment["id"])
    require(assignment["mode"] in MODES and assignment["plan_sha256"] == plan_sha,
            "unrecognized mode or study bound to a different plan")
    for key, names in (("checks", CHECKS), ("controls", spec["controls"])):
        _same_keys(data[key], names)
        require(all(type(v) is bool for v in data[key].values()), "checks must be booleans")
    origins = _names(assignment["origins"])
    schedules = _names(assignment["schedules"])
    _same_keys(data["rows"], origins)
    for row in data["rows"].values():
        _same_keys(row, spec["endpoints"])
    return assignment, data, origins, schedules


def _estimate(rows, key, item, critical):
    lo, hi = map(_number, item["range"])
    target, gap = _number(item["threshold"]), _number(item["gap"])
    n = len(rows)
    total = Fraction()
    missing = Counter()
    for row in rows.values():
        x = row[key]
        if type(x) is dict:
            record(x, "missing")
            missing[_name(x["missing"])] += 1
        else:
            value = _number(x)
            require(lo <= value <= hi, f"out of range origin contrast for {key}")
            total += value
    count = sum(missing.values())
    low, high = (total + count*lo) / n, (total + count*hi) / n
    radius, scale = critical
    width = hi - lo
    lower = max(lo, low - width*radius)
    upper = min(hi, high + width*radius)
    required = math.ceil(scale * (width/gap)**2)
    return dict(range=list(item["range"]), threshold=item["threshold"], gap=item["gap"],
                assigned=n, observed=n-count, missing=count, missing_reasons=dict(missing),
                required_origins=required, mean=None if count else float(low),
                mean_bounds=[_out(low, -1), _out(high, 1)],
                interval=[_out(lower, -1), _out(upper, 1)],
                screen=low > target, lower_above=lower > target, upper_below=upper < target)


def _classify(raw, study, spec, reused):
    assignment, data, _, _ = study
    checks = data["checks"]
    mode = assignment["mode"]
    confirm = mode == "confirmation"
    controls = data["controls"]
    critical = _critical(len(spec["endpoints"]), len(data["rows"]))
    estimates = {k: _estimate(data["rows"], k, v, critical)
                 for k, v in sorted(spec["endpoints"].items())}
    reasons = [f"CHECK_FAILED/{k}" for k in _INTEGRITY if not checks[k]]
    reasons.extend(f"CONTROL_FAILED/{k}" for k in sorted(controls) if not controls[k])
    invalid = bool(reasons)
    reasons.extend(f"CHECK_FAILED/{k}" for k in _COMMON if not checks[k])
    if confirm:
        reasons.extend(f"CHECK_FAILED/{k}" for k in _CONFIRM if not checks[k])
        if reused:
            reasons.append("DEVELOPMENT_REUSE")
        reasons.extend(f"UNDERPOWERED/{k}" for k, e in estimates.items()
                       if e["observed"] < e["required_origins"])

    validity = "INVALID" if invalid else ("LIMITED" if reasons else "VALID")
    state = "INSUFFICIENT_EVIDENCE"
    against = []
    if not reasons:
        if confirm:
            against = [k for k, e in estimates.items() if e["upper_below"]]
            if all(e["lower_above"] for e in estimates.values()):
                state = "DEMONSTRATED"
            elif against:
                state = "EVIDENCE_AGAINST"
            else:
                reasons.append("BOUNDS_UNRESOLVED")
        elif all(e["screen"] for e in estimates.values()):
            state = "PRELIMINARY"
        else:
            reasons.append("SCREEN_UNMET")
    return dict(id=assignment["id"], mode=mode, state=state, validity=validity, reasons=reasons,
                checks=dict(checks), controls=dict(controls), against=against,
                endpoints={} if invalid else estimates,
                assignment_sha256=data["assignment"]["sha256"], study_sha256=raw["sha256"])


def assess(payload, *, development_origins=(), development_schedules=(), tick=None):
    """Reduce one common scope. Load JSON using records.load or records.loads."""
    record(payload, "schema plan studies")
    require(payload["schema"] == "eimf.evidence-input.v1" and type(payload["studies"]) is list,
            "invalid evidence input")
    spec = _registry(payload["plan"])
    plan_sha = payload["plan"]["sha256"]
    studies = {}
    development_origins, development_schedules = set(development_origins), set(development_schedules)
    for raw in payload["studies"]:
        study = _study(raw, plan_sha, spec)
        assignment, _, origins, schedules = study
        if tick is not None:
            require(assignment.get("tick") == tick, "assignment is missing or bound to another tick")
        name = assignment["id"]
        require(name not in studies, "duplicate study ID")
        studies[name] = raw, study
        if assignment["mode"] != "confirmation":
            development_origins.update(origins)
            development_schedules.update(schedules)

    receipts = []
    successes = []
    for name in sorted(studies):
        raw, study = studies[name]
        _, _, origins, schedules = study
        reused = (not development_origins.isdisjoint(origins)
                  or not development_schedules.isdisjoint(schedules))
        receipt = _classify(raw, study, spec, reused)
        receipts.append(receipt)
        if receipt["state"] == "DEMONSTRATED":
            successes.append((name, origins, schedules))

    states = {r["state"] for r in receipts}
    reasons = []
    pair = None
    if not states:
        state = "NOT_ASSESSED"
    elif successes and "EVIDENCE_AGAINST" in states:
        state = "INSUFFICIENT_EVIDENCE"
        reasons.append("CONFLICTING_CONFIRMATIONS")
    elif successes:
        pair = next(([a, b] for (a, origins, schedules), (b, other, draws)
                     in combinations(successes, 2)
                     if origins.isdisjoint(other) and schedules.isdisjoint(draws)), None)
        state = "INDEPENDENTLY_REPLICATED" if pair else "DEMONSTRATED"
        if not pair:
            reasons.append("DEPENDENT_REPLICATION" if len(successes) > 1 else "REPLICATION_PENDING")
    elif "EVIDENCE_AGAINST" in states:
        state = "EVIDENCE_AGAINST"
    elif "PRELIMINARY" in states:
        state = "PRELIMINARY"
    else:
        state = "INSUFFICIENT_EVIDENCE"
        reasons.append("NO_DECISIVE_STUDY")
    return dict(schema="eimf.evidence-assessment.v1", state=state, reasons=reasons,
                capability=spec["capability"], scope=spec["scope"], route=spec["route"],
                plan_sha256=plan_sha, protocol_sha256=spec["protocol_sha256"],
                endpoints=len(spec["endpoints"]), per_study_alpha=0.05, design_power=0.90,
                error_scope="within_study", aggregate_alpha=None, tick=tick,
                replicated_pair=pair, studies=receipts,
                assurance="Conditional on external attestations. Checksums do not authenticate issuers.",
                execution_authority=False)
