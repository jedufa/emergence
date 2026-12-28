"""Read-only Duet history from observed status and finalized compact reports."""

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re

from engine.campaigns.report_only_closeout import read_report_markdown_v1

from . import observe, panel, wire

REPORT_NAME = re.compile(r"(duet-[a-z0-9-]+-[0-9]{3,6})\.md")
REVISION = re.compile(r"[a-f0-9]{40}")
FENCE = re.compile(r"\n```json\n(.*?)\n```\n", re.DOTALL)
RETIREMENT_MARKER = b"\n<!-- EIEL_REPORT_ONLY_CLEANUP_V1\n"
LIMIT = 1024 * 1024
ANALYSIS = wire.sha(Path(__file__).read_bytes())


def campaign_id(root):
    return "campaign-" + wire.sha(str(root).encode())[:20]


@dataclass(frozen=True)
class Report:
    job_id: str
    digest: str
    plan_sha256: str
    source_revision: str
    observed_at: str
    progress: dict
    science: dict


def count(value):
    if type(value) is not int or not 0 <= value <= (1 << 53) - 1:
        raise ValueError("invalid native counter")
    return value


def project_report(path):
    match = REPORT_NAME.fullmatch(path.name)
    if not match:
        raise ValueError("unsupported campaign report name")
    with observe.directory(None, str(path.parent)) as directory:
        raw = observe.bounded(directory, path.name, LIMIT)
    if RETIREMENT_MARKER not in raw:
        raise ValueError("report has no finalized retirement receipt")
    body = read_report_markdown_v1(path)
    if not raw.startswith(body.encode("utf-8")):
        raise ValueError("report changed during verification")
    results = FENCE.findall(body)
    if len(results) != 1:
        raise ValueError("expected one typed result")
    value = json.loads(results[0], object_pairs_hook=wire.unique)
    revision = value["source_commit"]
    plan = value["plan_sha256"]
    if (value["id"] != match[1] or not REVISION.fullmatch(revision) or not observe.DIGEST.fullmatch(plan)
            or not observe.DIGEST.fullmatch(value["disposition_sha256"])):
        raise ValueError("report provenance does not match the run")
    evidence, result, design = value["evidence"], value["analysis"], value["experiment"]
    total, completed = count(evidence["total"]), count(evidence["completed"])
    if evidence["runner"] != "vector4" or not total or total != completed:
        raise ValueError("report does not describe complete vector4 coverage")
    ticks = count(evidence["logical_world_ticks"])
    physical = count(evidence["physical_world_ticks"])
    if physical > ticks or not observe.DIGEST.fullmatch(evidence["assignments_sha256"]):
        raise ValueError("work-accounting or assignment identity mismatch")
    units, fields = count(result["units"]), count(result["fields_per_unit"])
    arms, weights = design["arms"], design["weights"]
    survivors = [count(n) for n in result["surviving_by_arm"]]
    if (not units or not 1 <= fields <= 16 or not 2 <= len(arms) <= 16
            or len(arms) != len(weights) or len(arms) != len(survivors)
            or units * fields * len(arms) != total or any(n > units * fields for n in survivors)
            or any(type(w) is not int or abs(w) > 4 for w in weights)
            or any(not isinstance(arm, list) or len(arm) != 3 or any(
                type(k) is not int or not 0 <= k <= 4 for k in arm) for arm in arms)):
        raise ValueError("report denominators do not reconcile")
    signs = {key: count(result[key]) for key in ("positive", "negative", "ties")}
    score, squares = result["score_sum"], result["score_squares"]
    expected = sum(n * w for n, w in zip(survivors, weights, strict=True)) / fields
    if (sum(signs.values()) != units or type(score) not in (int, float) or score != expected
            or type(squares) not in (int, float) or not math.isfinite(squares)
            or squares + 1e-10 < score * score / units):
        raise ValueError("report contrast and sign counts do not reconcile")
    for key in ("batch_seconds", "seconds"):
        v = evidence[key]
        if type(v) not in (int, float) or not math.isfinite(v) or v < 0:
            raise ValueError("invalid run timing")
    fixed_origin = design["fixed_origin"] is not None
    label = design["name"]
    if not isinstance(label, str) or not re.fullmatch(r"[a-z0-9-]{1,80}", label):
        raise ValueError("unrecognized report contrast label")
    science = dict(contrast_label=label, units=units,
                   unit="matched_field_of_one_founder" if fixed_origin else "independent_founder",
                   independent_founders=1 if fixed_origin else units,
                   fields_per_unit=fields, arm_parameters=arms,
                   survivors_by_arm=survivors, assigned_per_arm=units * fields, weights=weights,
                   mean_paired_effect=score / units, uncertainty=None,
                   early_extinctions=None, exclusions=None, **signs)
    progress = dict(assigned_rows=total, committed_rows=completed, in_flight_rows=0,
                    committed_batches=count(evidence["batches"]), logical_world_ticks=ticks,
                    physical_world_ticks=physical, active_batch_seconds=evidence["batch_seconds"],
                    elapsed_seconds=evidence["seconds"], eta_seconds=None)
    timestamp = path.stat().st_mtime
    root = path.parent / match[1] / "followup/durable/vector4/run"
    return Report(campaign_id(root), wire.sha(raw), plan, revision, panel.utc(timestamp), progress, science)


def recent_reports(policy, seen):
    """Consider only direct children of the configured observation roots."""
    for name in policy.get("monitor_roots", ()):
        root = Path(name)
        if not root.is_dir() or root.resolve() != root:
            continue
        paths = []
        try:
            with os.scandir(root) as entries:
                for index, entry in enumerate(entries):
                    if index >= 2048:
                        break
                    if REPORT_NAME.fullmatch(entry.name) and entry.is_file(follow_symlinks=False):
                        try:
                            stamp = entry.stat(follow_symlinks=False)
                        except FileNotFoundError:
                            continue
                        key = (entry.path, stamp.st_mtime_ns, stamp.st_size)
                        if key not in seen:
                            paths.append((stamp.st_mtime_ns, entry.path, key))
        except OSError:
            continue
        for _, name, key in sorted(paths, reverse=True)[:16]:
            path = Path(name)
            try:
                yield project_report(path)
            except (OSError, ValueError, TypeError, KeyError, RuntimeError, OverflowError):
                continue
            finally:
                seen.add(key)
