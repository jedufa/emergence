"""Small projections of *audited* Duet studies. No access to held-out outcomes.

Run the matching native audits first. These checks join the published tables,
but do not replace the original trajectory and journal checks.
"""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path

from mechanism import rules


def _check(ok):
    if not ok:
        raise ValueError("inconsistent scientific projection")


def _rows(path):
    with path.open(newline="", encoding="utf-8") as file:
        yield from csv.DictReader(file)


def _signature(vector):
    _check(isinstance(vector, list) and len(vector) == 7 and
           all(type(x) is int and abs(x) < 128 for x in vector) and vector[0] in (0, 1))
    return vector


def _read(survey, mechanism):
    summary = json.loads((survey / "summary.json").read_bytes())
    columns = ("seed", "living", "carriers", "forecast", "behavioral", "end", "restricted", "changed")
    rows = [{k: int(r[k]) if r[k] else None for k in columns}
            for r in _rows(survey / "origins.csv")]
    by_seed = {r["seed"]: r for r in rows}
    _check(len(rows) == len(by_seed) == summary["starts"])
    eligible = rules.select(rows, len(rows))
    summary.update(eligible_count=len(eligible), selected_count=0)
    if mechanism is None:
        return summary, by_seed, {}

    report = json.loads((mechanism / "report.json").read_bytes())
    selected = report["selected"]
    _check(report["eligible"] == eligible and selected == eligible[:8])
    _check(report["controls"] == 3 * len(selected))
    summary.update(selected_count=len(selected), controls=report["controls"],
                   challenge_world_ticks=report["challenge_world_ticks"],
                   executions=report["executions"])
    # The report alone omits whether removal actually altered action scores.
    probes = {}
    if selected:
        for p in _rows(mechanism / "probes.csv"):
            identity = p["op"] if p["probe"].startswith("check_") else p["probe"]
            if p["op"] == "remove":
                identity = tuple(_signature(json.loads(p["signature"])))
            key = int(p["origin"]), int(p["field"]), identity
            _check(key not in probes)
            probes[key] = p
    _check(len(probes) == report["executions"])

    records = {}
    for seed in selected:
        review = report["review"][str(seed)]
        r = by_seed[seed]
        _check(review["seed"] == seed and review["control"] == r["end"] > 0)
        _check(int(probes[seed, seed, "intact"]["end"]) == r["end"])
        _check(int(probes[seed, seed, "full"]["end"]) ==
               int(probes[seed, seed, "all"]["end"]) == r["restricted"] == 0)
        signatures = []
        seen = set()
        for group, probe in sorted(review["probes"].items()):
            sig = _signature(probe["signature"])
            original = probes[seed, seed, tuple(sig)]
            _check(int(original["end"]) == probe["removal"])
            checks = []
            for field in probe["checks"]:
                key = field["field"]
                _check(key != seed and key not in seen)
                seen.add(key)
                drop = probes[seed, key, tuple(sig)]
                _check(int(drop["end"]) == field["remove"] and
                       int(probes[seed, key, "intact"]["end"]) == field["intact"])
                checks.append(dict(field, altered=int(drop["altered"])))
            signatures.append(dict(group=group, signature=sig, removal=probe["removal"],
                                   retention=probe["retention"], altered=int(original["altered"]),
                                   checks=checks))
        _check(len(seen) in (0, 2))
        records[seed] = dict(origin=r, lag_four=review["fourth"], questions=review["questions"],
                             signatures=signatures)
    return summary, by_seed, records


def _informative(field):
    return field["intact"] > 0 and field["altered"] > 0


def _sample(rows, limit=2):
    # Reproducible, unrelated to the anomaly score or any unrevealed fields.
    return sorted(rows, key=lambda x: hashlib.sha256(f"v1/{x['seed']}".encode()).digest())[:limit]


def observe(survey: Path, mechanism: Path | None) -> dict:
    """Group related observations before handing them to the manager."""
    summary, rows, records = _read(survey, mechanism)
    evidence, questions = {}, []
    grouped = defaultdict(list)
    for seed, record in records.items():
        row = rows[seed]
        for probe in record["signatures"] or [None]:
            handle = f"obs{len(evidence) + 1}"
            observation = {k: v for k, v in record.items() if k != "signatures"}
            if probe:
                observation.update(probe)
            evidence[handle] = observation
            target = tuple(probe["signature"]) if probe else None
            reversed_effect = probe and probe["altered"] and any(
                _informative(f) and bool(f["remove"]) != bool(probe["removal"])
                for f in probe["checks"])
            if reversed_effect:
                reason = "Selective removal changed survival differently across fields."
            elif not row["forecast"] and row["changed"]:
                reason = "An intact survivor missed by the forecast failed the restriction."
            else:
                reason = None
            grouped[target].append((handle, reason))

    for signature, cases in grouped.items():
        handle, contradiction = next((c for c in cases if c[1]), cases[0])
        repeated = len(cases) > 1
        question = (f"Does selective removal of {list(signature)} prevent survival on both "
                    "informative fields? Compare new founders separately." if signature else
                    "Which control could distinguish redundancy from an unmeasured output?")
        reason = contradiction or f"Unresolved mechanism in {len(cases)} selected origin(s)."
        questions.append(dict(question=question, priority=0 if contradiction else 1 if repeated else 2,
                              target=list(signature) if signature else None, handle=handle, reason=reason))

    # Carry representative counterexamples and controls even if they did not
    # win the native selection. A failed founder never becomes a forecast miss.
    groups = defaultdict(list)
    for seed, r in rows.items():
        if seed in records:
            continue
        if not r["living"]:
            groups["extinct"].append(r)
        elif bool(r["forecast"]) != bool(r["end"]):
            groups["forecast"].append(r)
        else:
            groups["ordinary"].append(r)
    for label in ("extinct", "ordinary", "forecast"):
        for i, row in enumerate(_sample(groups[label]), 1):
            evidence[f"{label}{i}"] = row
    if groups["forecast"] and (len(groups["forecast"]) >= 2 or mechanism is not None):
        questions.append(dict(question="What explains the forecast errors outside the selected origins?",
                              priority=3, target=None, handle="forecast1",
                              reason=f"{len(groups['forecast'])} additional forecast error(s)."))
    return dict(summary=summary, evidence=evidence, questions=sorted(questions, key=lambda q: q["priority"]))


def evaluate(survey: Path, mechanism: Path, target: list[int], fresh: bool) -> dict:
    """Test a frozen selective-removal claim on alternate fields only."""
    _signature(target)
    summary, _, records = _read(survey, mechanism)
    counts = dict(starts=summary["starts"], entrants=summary["entrants"],
                  eligible=summary["eligible_count"], selected=len(records),
                  matched_origins=0, informative=0, losses=0, reversals=0,
                  contradictions=0, repeated_origins=0)
    exclusions = Counter()
    origins = []
    paired = False
    for seed, record in records.items():
        fields = []
        matches = [p for p in record["signatures"] if p["signature"] == target]
        counts["matched_origins"] += bool(matches)
        if matches and len(matches[0]["checks"]) == 2:
            paired = True
        reversals = 0
        for probe in record["signatures"]:
            for f in probe["checks"]:
                if probe["signature"] != target:
                    outcome = "different_signature"
                elif not f["intact"]:
                    outcome = "intact_extinct"
                elif not f["altered"]:
                    outcome = "unchanged_scores"
                else:
                    outcome = "contradiction" if f["remove"] else "loss"
                    counts["informative"] += 1
                    counts["contradictions" if f["remove"] else "losses"] += 1
                    if probe["altered"] and bool(f["remove"]) != bool(probe["removal"]):
                        reversals += 1
                if outcome not in ("contradiction", "loss"):
                    exclusions[outcome] += 1
                fields.append(dict(f, signature=probe["signature"], outcome=outcome))
        if not fields:
            exclusions["no_transfer"] += 2
        losses = sum(f["outcome"] == "loss" for f in fields)
        contradictions = sum(f["outcome"] == "contradiction" for f in fields)
        counts["repeated_origins"] += losses == 2
        counts["reversals"] += reversals
        origins.append(dict(seed=seed, fields=fields, losses=losses, reversals=reversals,
                            untested_fields=2 - len(fields), contradictions=contradictions,
                            original_removal=matches[0]["removal"] if matches else None))
    counts["excluded_fields"] = sum(exclusions.values())
    counts["selection_rate"] = len(records) / counts["starts"]
    verdict = ("contradicted" if counts["contradictions"] else
               "local_repeatability" if counts["repeated_origins"] else "unresolved")
    return dict(analysis="matched_removal.v1", target=target, fresh=fresh, verdict=verdict,
                counts=counts, exclusions=dict(exclusions), origins=origins,
                needs_targeted_protocol=verdict == "unresolved" and not paired)
