"""Offline checks for the public ERG projections.

verify(directory) returns {stem: (plan, record)} for the evidence under data/.
Held attempts have no scientific summary. The check regenerates native plan
bytes, not private receipts or export bytes. The latter hashes are references
for a custodian with the original files. No device or network access.
"""
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
PREFIX = 57_600
CHALLENGE = 14_400
# Bind each deployed analysis to the source recorded on its frozen plan.
ORIGINAL = "9059fb287ae1cf979b378b662818895a20f403e2"
EXPANDED = "827b8358421880ae7b45740425e3a79122f5c83e"
REPAIRED = "45a77d68cec75347e6039747cb3abd9b854f186a"
RECOVERY = "28ef4430de03ecb5f81602c1108c3e88e4670c88"
RESUMED = "da7628d580f3d17c929b5965d8c05517002164cd"
SHARED = "358dbb2b2aafacd3c92219bb04abb05d7e58b73a"
PIPELINE = "d370e9ca9cef1c814ee44b288bc8bb9515116d8d"
D2_SHARED = "56cc2ef3d9329c1909ce6cdc6c774c14e3004bc1"
ANALYSES = {
    D2_SHARED: "5c05d746293bec914389158324a3fed822d0fe48b6a570a0faab7d2cf743cca0",
    PIPELINE: "5c05d746293bec914389158324a3fed822d0fe48b6a570a0faab7d2cf743cca0",
    SHARED: "5c05d746293bec914389158324a3fed822d0fe48b6a570a0faab7d2cf743cca0",
    RESUMED: "5c05d746293bec914389158324a3fed822d0fe48b6a570a0faab7d2cf743cca0",
    RECOVERY: "5c05d746293bec914389158324a3fed822d0fe48b6a570a0faab7d2cf743cca0",
    REPAIRED: "5c05d746293bec914389158324a3fed822d0fe48b6a570a0faab7d2cf743cca0",
    ORIGINAL: "19ff1b691e48bf3ce25d8f317476eb724dfc1798ce8d20052faf10dea6da46c9",
    EXPANDED: "5c05d746293bec914389158324a3fed822d0fe48b6a570a0faab7d2cf743cca0",
}


def require(condition, where):
    if not condition:
        raise ValueError(where)


def unique(pairs):
    result = dict(pairs)
    require(len(pairs) == len(result), "duplicate JSON key")
    return result


def read(path):
    def reject(value):
        raise ValueError(f"nonfinite JSON value {value}")
    return json.loads(path.read_bytes(), object_pairs_hook=unique, parse_constant=reject)


def count(obj, key, upper=None):
    value = obj[key]
    require(type(value) is int and value >= 0 and (upper is None or value <= upper), key)
    return value


def exact(obj, **expected):
    for key, value in expected.items():
        require(type(obj[key]) is type(value) and obj[key] == value, key)


def keys(n):
    """Public rehearsal assignment, cuda/mission.py panel(dry=True)."""
    return [(2_738_000_000 + (717_217 * i + 18_941) % 1_000_000,
             2_738_500_000 + i) for i in range(n)]


def native_digest(plan):
    """Hash the exact ordered seven-column GPU input, independently of ERG."""
    h = hashlib.sha256()
    for seed, field in keys(plan["founders"]):
        for arm in plan["arms"]:
            line = (f"{seed} {arm['mode']} {arm['law']} {arm['intervention']} "
                    f"{field} {plan['prefix_ticks']} {plan['challenge_ticks']}\n")
            h.update(line.encode("ascii"))
    return h.hexdigest()


def check_plan(plan):
    exact(plan, template="duet.vector4.panel.v1", design_role="exploratory",
          prefix_ticks=PREFIX, challenge_ticks=CHALLENGE)
    require(0 < count(plan, "founders", 8192), "founders")
    require(0 < count(plan, "max_batch_width", 128), "batch width")
    require(2 <= len(plan["arms"]) <= 16, "arm count")
    for key in ("question", "hypothesis", "alternative", "prediction", "falsifier"):
        require(isinstance(plan[key], str) and plan[key].strip(), key)
    for key, limit in (("max_gpu_seconds", 604800), ("max_elapsed_seconds", 604800),
                       ("max_artifact_bytes", 10**12)):
        require(0 < count(plan["budget"], key, limit), key)
    conditions = {}
    for arm in plan["arms"]:
        name = arm["arm_id"]
        require(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,95}", name), "arm label")
        spec = count(arm, "mode", 2), count(arm, "law", 4), count(arm, "intervention", 4)
        require(name not in conditions and spec not in conditions.values(), "duplicate arm")
        require((spec[1], spec[2]) in {(0, 0), (2, 0), (0, 4)} or
                (spec[0] and spec[1] == 0 and spec[2] in (1, 2)), "uncommissioned condition")
        conditions[name] = spec
    require(plan["control_arm"] in conditions, "missing control")
    return conditions


def check_work(plan, record, complete):
    rows, perf = record["rows"], record["performance"]
    total = plan["founders"] * len(plan["arms"])
    exact(rows, assigned_rows=total)
    done = count(rows, "committed_rows", total)
    batches = count(rows, "committed_batches", done)
    require(done <= batches * plan["max_batch_width"], "batch coverage")
    prior = record.get("prior_hold")
    if prior is not None:
        require(complete and "prior_hold" not in prior, "invalid recovery")
        exact(prior, state="held", terminal_reason="gpu_telemetry_unknown",
              **{k: record[k] for k in ("engine_sha256", "source_revision",
                                        "native_plan_sha256", "plan_sha256")})
        check(plan, prior)
        require(timestamp(prior["updated_at"]) <= timestamp(record["updated_at"]), "hold time")
        for key in ("committed_rows", "committed_batches"):
            require(prior["rows"][key] <= rows[key], "recovery progress")
        for key in ("logical_world_ticks", "physical_world_ticks"):
            require(prior["performance"][key] <= perf[key], "recovery ticks")
    if complete:
        exact(rows, committed_rows=total, in_flight_rows=0)
        if prior is None:
            exact(perf, eta_method=None, eta_seconds=None)
        else:
            # Host recovery kept these fields from the stopped attempt.
            # They cannot measure throughput across a restart.
            exact(perf, **{k: prior["performance"][k] for k in
                           ("eta_method", "eta_seconds", "active_batch_seconds")})
    else:
        # A hold can retain the last *observed* in-flight count. It does
        # not certify completion, ongoing activity, or any of those rows.
        if rows["in_flight_rows"] is not None:
            count(rows, "in_flight_rows", min(total - done, plan["max_batch_width"]))
    logical = count(perf, "logical_world_ticks", done * (PREFIX + CHALLENGE))
    physical = count(perf, "physical_world_ticks", logical)
    require((not done and not logical) or (done and physical), "missing tick work")
    count(perf, "failed_attempts")
    for key in ("active_batch_seconds", "elapsed_seconds", "attempted_gpu_seconds", "charged_gpu_seconds"):
        value = perf[key]
        require(type(value) in (float, int) and math.isfinite(value) and value >= 0, key)
    active, elapsed = perf["active_batch_seconds"], perf["elapsed_seconds"]
    require(active <= elapsed + 1 and (not done or active > 0 or prior is not None), "elapsed time")
    if complete:
        require(elapsed > 0 and perf["charged_gpu_seconds"] <= plan["budget"]["max_gpu_seconds"]
                and elapsed <= plan["budget"]["max_elapsed_seconds"], "elapsed or charged budget")
    for key, ticks, seconds in (
        ("logical_ticks_per_active_batch_second", logical, active),
        ("physical_ticks_per_active_batch_second", physical, active),
        ("physical_ticks_per_reported_elapsed_second", physical, elapsed),
    ):
        exact(perf, **{key: round(ticks / seconds, 1) if seconds else None})


def check_summary(plan, record, conditions):
    """Return disjoint counts per condition and per ordered outcome pair."""
    s = record["summary"]
    require(record["source_revision"] in ANALYSES, "unrecognized analysis revision")
    n, control = plan["founders"], plan["control_arm"]
    total = n * len(conditions)
    exact(s, assigned_rows=total, committed_rows=total, independent_founders=n,
          observed_founders=n, missing_rows=0, contradictions=[], truncated=False,
          analysis_sha256=ANALYSES[record["source_revision"]], **{k: record[k] for k in (
              "source_revision", "audit_state", "plan_sha256", "native_receipt_sha256")})
    require(re.fullmatch("[0-9a-f]{64}", s["snapshot_sha256"]), "snapshot digest")
    for key in ("controls", "limitations"):
        require(isinstance(s[key], list) and s[key] and
                all(isinstance(v, str) and v.strip() for v in s[key]), key)
    require(timestamp(s["observed_at"]) <= timestamp(record["updated_at"]), "observation time")
    require([a["arm_id"] for a in s["arms"]] == list(conditions), "arm order")
    counts, entrants, alive = {}, {}, {}
    early = logical_min = challenge_min = 0
    for a in s["arms"]:
        name = a["arm_id"]
        cond = conditions[name]
        entry = count(a, "challenge_entrants", n)
        require(entrants.setdefault(cond[0], entry) == entry, "shared development")
        saved = alive[name] = count(a, "survived_challenge", entry)
        exact(a, assigned_rows=n, observed_rows=n, missing_rows=0,
              early_extinctions=n - entry, informative_controls=entry if name == control else 0)
        counts[cond] = (n - entry, entry - saved, saved)
        early += n - entry
        logical_min += n - entry + entry * PREFIX
        challenge_min += saved * CHALLENGE + (entry - saved)
    exact(s, early_extinctions=early)
    # Development can be shared within a growth mode. Every live fork
    # requires its own challenge, even when two final outcomes coincide.
    physical_min = sum(n - e + e * PREFIX for e in entrants.values()) + challenge_min
    perf = record["performance"]
    require(physical_min <= perf["physical_world_ticks"], "physical tick floor")
    require(logical_min + challenge_min <= perf["logical_world_ticks"] <=
            total * PREFIX + (total - early) * CHALLENGE, "logical tick range")

    treatments = [k for k in conditions if k != control]
    require(len(s["contrasts"]) == len(treatments), "contrast count")
    for i, (name, c) in enumerate(zip(treatments, s["contrasts"]), 1):
        loss = count(c, "negative_pairs", alive[control])
        gain = count(c, "positive_pairs", n - alive[control])
        both = alive[control] - loss
        neither = n - alive[control] - gain
        require(both + gain == alive[name], "paired marginal")
        exact(c, comparison_id=f"contrast-{i}", control_arm=control, treatment_arm=name,
              unit="founder", planned_pairs=n, complete_pairs=n, excluded_pairs=0,
              informative_pairs=gain + loss, tied_pairs=both + neither,
              effect=(gain - loss) / n, uncertainty=None)
        a, b = conditions[control], conditions[name]
        if a[0] == b[0]:
            require(n - neither <= entrants[a[0]], "surviving union exceeds entrants")
        # Normalize orientation, including reversed controls and renamed arms.
        if a > b:
            a, b, gain, loss = b, a, loss, gain
        counts[a, b] = (neither, gain, loss, both)
    return counts


def timestamp(value):
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    require(dt.tzinfo is not None, "missing time zone")
    return dt


def check(plan, record):
    """Check one record. Held attempts contribute no observed outcomes."""
    conditions = check_plan(plan)
    require(re.fullmatch("[0-9a-f]{40}", record["source_revision"]), "source revision")
    for k in ("engine_sha256", "plan_sha256", "native_plan_sha256"):
        require(re.fullmatch("[0-9a-f]{64}", record[k]), k)
    exact(record, engine_sha256=plan["engine_sha256"], native_plan_sha256=native_digest(plan))
    timestamp(record["updated_at"])
    check_work(plan, record, record["state"] == "completed")
    if record["state"] == "held":
        exact(record, audit_state="not_started", native_receipt_sha256=None)
        require(isinstance(record["terminal_reason"], str) and record["terminal_reason"] and
                "summary" not in record and
                "export_sha256" not in record, "held attempt cannot be evidence")
        return {}
    exact(record, state="completed", audit_state="verified_complete", terminal_reason=None)
    for k in ("native_receipt_sha256", "export_sha256"):
        require(re.fullmatch("[0-9a-f]{64}", record[k]), k)
    return check_summary(plan, record, conditions)


def check_failed(plan, record):
    """Validate a terminal incident without turning its progress into evidence."""
    exact(record, state="failed", audit_state="not_started", native_receipt_sha256=None,
          terminal_reason="native_execution_failed", retryable=False)
    require(not {"summary", "export_sha256", "prior_hold"}.intersection(record),
            "failed attempt cannot be evidence")
    check_plan(plan)
    exact(record, engine_sha256=plan["engine_sha256"], native_plan_sha256=native_digest(plan))
    require(record["source_revision"] in ANALYSES and
            re.fullmatch("[0-9a-f]{64}", record["plan_sha256"]), "failed plan identity")
    timestamp(record["updated_at"])
    check_work(plan, record, False)


def check_recovery(plan, incident, final):
    """Match the two observations without counting any incomplete rows."""
    check_failed(plan, incident)
    exact(final, state="completed", audit_state="verified_complete", **{
        k: incident[k] for k in ("engine_sha256", "source_revision",
                                 "native_plan_sha256", "plan_sha256")})
    require(timestamp(final["updated_at"]) > timestamp(incident["updated_at"]),
            "out-of-order recovery")
    for section, metrics in (("rows", ("committed_rows", "committed_batches")),
                             ("performance", ("physical_world_ticks", "logical_world_ticks"))):
        for metric in metrics:
            require(incident[section][metric] <= final[section][metric], "lost prefix")
    # The host may retain progress counters from the failed snapshot.
    # This association verifies the plan only. The private evidence custodian
    # additionally matches the original job, snapshot and export bytes.


def verify(root=HERE):
    """Read and validate the public projections. See module docstring."""
    for path in sorted((Path(root) / "attempts").glob("*.json")):
        check_failed(read(Path(root) / "plans" / path.name), read(path))
    panels, shared = {}, {}
    for path in sorted((Path(root) / "data").glob("*.json")):
        try:
            plan, record = read(Path(root) / "plans" / path.name), read(path)
            counts = check(plan, record)
            prior = Path(root) / "attempts" / path.name
            if prior.exists():
                check_recovery(plan, read(prior), record)
        except (KeyError, ValueError, TypeError, OSError, OverflowError, AttributeError) as exc:
            raise ValueError(f"{path.name}: {exc}") from exc
        panels[path.stem] = plan, record
        for cond, cells in counts.items():
            shared.setdefault((record["engine_sha256"], cond), []).append(
                (plan["founders"], path.stem, cells))
    require(panels, "empty evidence directory")
    # All panels use prefixes of the same assignment recipe. Within the same
    # engine, every disjoint outcome cell must be monotone across prefixes.
    # This implies equality at equal N, but does not identify individuals.
    check_shared(shared)
    return panels


def check_shared(shared):
    for series in shared.values():
        series.sort()
        for (_, a, old), (_, b, new) in zip(series, series[1:]):
            require(all(x <= y for x, y in zip(old, new)), f"inconsistent shared counts: {a}, {b}")


if __name__ == "__main__":
    for name, (plan, record) in verify().items():
        seeds, fields = map(set, zip(*keys(plan["founders"])))
        print(name, record["state"], "rows", record["rows"]["committed_rows"],
              "founders assigned", len(seeds), "cross-role key overlaps", len(seeds & fields))
