"""Descriptive whole-task measurements from private, operator-matched sessions."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

from . import ROOT
from .benchmark import percent, _reported_usage as usage

SCHEMA = "assist.evaluation.v1"
TARGETS = {"research": 60, "engineering": 50}
KINDS = {"small": 2, "medium": 2, "repair": 1, "review": 1}
TOKENS = ("total_tokens", "input_tokens", "cached_input_tokens", "output_tokens", "uncached_input_tokens")
USAGE = (*TOKENS, "tool_calls", "compactions", "searches_before_edit")
CHECKS = ("critical_misses", "defects", "failed_reviews", "recovery_failures", "retries", "rework")
SIDES = ("before", "after")


class Invalid(ValueError):
    """Only fixed messages, never private content, identifiers or paths."""


def require(value, message):
    if not value:
        raise Invalid(message)


def unique(pairs):
    result = dict(pairs)
    require(len(pairs) == len(result), "duplicate JSON key")
    return result


def private(path):
    path = Path(path).resolve(strict=True)
    require(path.is_file() and not path.is_relative_to(ROOT), "expected a local file outside the checkout")
    return path


def stamp(path):
    s = path.stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def session(path, seen, profiles, snapshots):
    """Check identity across all packages before combining any reported usage."""
    path = private(path)
    start = stamp(path)
    require(path not in snapshots, "duplicate session file")
    snapshots[path] = start
    h, ids, versions = hashlib.sha256(), set(), set()
    latest, high = {}, {}
    with path.open("rb") as stream:
        for raw in stream:
            h.update(raw)
            row = json.loads(raw, object_pairs_hook=unique)
            require(isinstance(row, dict), "expected session JSON objects")
            data = row.get("payload") or {}
            require(isinstance(data, dict), "invalid session payload")
            if row.get("type") == "session_meta":
                for field in ("id", "session_id"):
                    marker = data.get(field)
                    if marker is not None:
                        require(isinstance(marker, str) and marker.strip(), "invalid session identity")
                        ids.add(marker.strip())
                if data.get("cli_version"):
                    require(isinstance(data["cli_version"], str), "invalid CLI version")
                    versions.add(data["cli_version"])
            if row.get("type") in ("session_meta", "turn_context"):
                for name in ("model_provider", "model"):
                    if data.get(name):
                        profiles[name].add(data[name])
            if data.get("type") == "task_started":
                latest = {}
            if data.get("type") == "token_count":
                latest = (data.get("info") or {}).get("total_token_usage") or {}
                for key in TOKENS[:-1]:
                    val = latest.get(key)
                    if val is not None:
                        require(type(val) is int and val >= high.get(key, 0), "invalid or decreasing counters")
                        high[key] = val
    require(start[2] and len(ids) <= 1, "empty session or multiple identities")
    require(not seen.intersection(ids) and h.digest() not in seen, "duplicate session identity or content")
    seen.update(ids)
    seen.add(h.digest())
    profiles["cli_version"].update(versions)
    counts = usage(path)
    require(stamp(path) == start, "session changed during evaluation")
    # Neither a new task nor a final event without totals inherits older counters.
    if not latest:
        counts.update(dict.fromkeys(TOKENS))
    return dict(counts, missing_ids=int(not ids), missing_versions=int(not versions))


def total(rows, field):
    values = [r.get(field) for r in rows]
    return sum(values) if None not in values else None


def arm(data, base, seen, profiles, snapshots):
    require(isinstance(data, dict) and data.keys() <= {"sessions", "accepted", "allowance_pct", *CHECKS},
            "unknown or malformed task measurements")
    files = data.get("sessions")
    require(isinstance(files, list) and files and all(isinstance(s, str) and s for s in files),
            "each side needs its session files")
    accepted = data.get("accepted")
    require(accepted is None or type(accepted) is bool, "accepted must be boolean or null")
    allowance = data.get("allowance_pct")
    require(allowance is None or (type(allowance) in (float, int) and math.isfinite(allowance) and allowance > 0),
            "provide positive measured allowance percentage points or null")
    checks = {k:data.get(k) for k in CHECKS}
    require(all(v is None or type(v) is int and v >= 0 for v in checks.values()), "invalid review count")
    sessions = [session(base/path, seen, profiles, snapshots) for path in files]
    counts = {k:total(sessions, k) for k in (*USAGE, "missing_ids", "missing_versions")}
    return dict(counts, **checks, sessions=len(files), accepted=accepted, allowance_pct=allowance)


def aggregate(rows):
    sums = {k:total(rows, k) for k in rows[0]}
    missing = Counter(k for row in rows for k, v in row.items() if v is None)
    # Incomplete reviews cannot erase known failures on other tasks.
    partial = {k:sum(row[k] or 0 for row in rows) for k in CHECKS if 0 < missing[k] < len(rows)}
    accepted, allowance = sums["accepted"], sums["allowance_pct"]
    tokens = sums["total_tokens"]
    return dict(sums, missing_tasks=missing, partial_review_counts=partial,
                known_accepted=sum(r["accepted"] is True for r in rows),
                known_unaccepted=sum(r["accepted"] is False for r in rows),
                tokens_per_accepted=tokens/accepted if accepted and tokens is not None else None,
                input_per_accepted=sums["input_tokens"]/accepted if accepted and sums["input_tokens"] is not None else None,
                accepted_per_10pct=10*accepted/allowance if allowance and accepted is not None else None)


def summarize(kind, pairs):
    sides = {side:aggregate([pair[side] for pair in pairs]) for side in SIDES}
    a, b = sides["before"], sides["after"]
    regressions = Counter()
    for pair in pairs:
        left, right = pair["before"], pair["after"]
        if left["accepted"] is True and right["accepted"] is False:
            regressions["lost_acceptance"] += 1
        for key in CHECKS:
            if None not in (left[key], right[key]) and left[key] < right[key]:
                regressions[key] += 1
    report = dict(sides, pairs=len(pairs), regressions=regressions,
                  flags=Counter(flag for row in pairs for flag in row["flags"]),
                  target_reduction_pct=TARGETS[kind], reduction_pct=None, target_critical_misses=0)
    identified = not (a["missing_ids"] or b["missing_ids"])
    if identified and None not in (a["total_tokens"], b["total_tokens"]):
        report["reduction_pct"] = percent(a["total_tokens"], b["total_tokens"])
    if kind == "research":
        x, y = a["accepted_per_10pct"], b["accepted_per_10pct"]
        factor = y/x if identified and x and y is not None else None
        report.update(target_factor=[2, 3], accepted_per_allowance_factor=factor)
    return report


def evaluate(path, full=False):
    try:
        path = private(path)
        snapshots = {path:stamp(path)}
        document = json.loads(path.read_bytes(), object_pairs_hook=unique)
        require(isinstance(document, dict) and set(document) == {"schema", "pairs"} and
                document["schema"] == SCHEMA and isinstance(document["pairs"], list) and document["pairs"],
                "expected assist.evaluation.v1 with nonempty pairs")
        seen, tasks, rows = set(), set(), []
        mix, order = Counter(), Counter()
        for task in document["pairs"]:
            require(isinstance(task, dict) and task.keys() <= {"id", "class", "matched", "kind", "first", *SIDES}
                    and task.get("class") in TARGETS, "invalid matched task")
            name = task.get("id")
            require(isinstance(name, str) and name.strip() and name.strip() not in tasks, "missing or duplicate task id")
            tasks.add(name.strip())
            kind, first = task.get("kind"), task.get("first")
            require(kind in (*KINDS, "other", None) and first in (*SIDES, None), "invalid package kind or order")
            mix[kind or "unknown"] += 1
            order[first or "unknown"] += 1
            matched = task.get("matched")
            require(matched is None or type(matched) is bool, "invalid matching review")
            profiles = {key:set() for key in ("cli_version", "model_provider", "model")}
            pair = {side:arm(task.get(side), path.parent, seen, profiles, snapshots) for side in SIDES}
            flags = [key+"_drift" for key, values in profiles.items() if len(values) > 1]
            if not matched:
                flags.append("unmatched" if matched is False else "matching_unknown")
            rows.append(dict(pair, category=task["class"], kind=kind, first=first, flags=flags))
        require(all(stamp(p) == original for p, original in snapshots.items()), "private input changed during evaluation")
        groups = {c:summarize(c, part) for c in TARGETS if (part := [r for r in rows if r["category"] == c])}
        report = dict(schema=SCHEMA, pairs=len(rows), by_class=groups, package_mix=mix, first=order,
                      protocol_minimum=KINDS, scope="Descriptive only. Review matching, missing data, safety and "
                      "protocol evidence manually. No A/B decision or allowance estimate.")
        if full:
            report["details"] = rows
        json.dumps(report, allow_nan=False)
        return report
    except Invalid:
        raise
    except (OSError, ValueError, TypeError, KeyError, AttributeError, IndexError, OverflowError, RuntimeError):
        raise Invalid("unreadable, malformed or unsupported private input") from None


def register(subparsers):
    parser = subparsers.add_parser("evaluate", help="summarize private paired tasks and measured allowance offline")
    parser.add_argument("file", type=Path, metavar="FILE")
    parser.set_defaults(handler=lambda args: evaluate(args.file, args.full))
