"""Offline evidence available for Duet vector4. No device or gateway calls."""

from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace


PROMOTION = Path(__file__).resolve().parents[1] / "experience/cuda/PROMOTION.md"
REPORT_SHA256 = "f48393adebfcc28f83a10a7d57db58aa793bf293ff6331d8399ff6a569520f36"


def _published():
    # These are attributed report values. Never synthesize rows or independent origins.
    report = PROMOTION.read_bytes()
    if sha256(report).hexdigest() != REPORT_SHA256:
        raise ValueError("review changed vector4 promotion report before using attributed counts")
    metrics = {}
    for line in report.decode("utf-8").splitlines():
        if line.startswith("| "):
            _, label, _, value, _ = line.split("|")
            metrics[label.strip()] = value.strip().replace(",", "")
    return {
        "source": "experience/cuda/PROMOTION.md",
        "sha256": REPORT_SHA256,
        "status": "reported_only",
        "hardware_scope": "compute capability 7.5",
        "executed_world_ticks": int(metrics["Executed world ticks"]),
        "logical_world_ticks": int(metrics["Logical world ticks"]),
        "alive_at_fork": int(metrics["Worlds alive at fork"]),
        "alive_at_end": int(metrics["Worlds alive at end"]),
    }


def build():
    """Reconcile the archived CPU controls separately from the reported GPU replay."""
    from tools.assist.investigate import archive
    from ..experience.cuda.backend import COLUMNS

    evidence = archive(SimpleNamespace(results=None, full=True))
    if not evidence["ok"] or evidence["comparison"] != "none":
        raise ValueError("invalid vector4 control source")
    rows = evidence.pop("counters")
    origins = defaultdict(list)
    for case in rows:
        row = dict(zip(COLUMNS, map(int, case["row"].split()), strict=True))
        origins[row["seed"]].append(row)

    def counts(group):
        entered = sum(row["entry_active"] > 0 for row in group)
        remaining = sum(row["active"] > 0 for row in group)
        return dict(cases=len(group), lost_before_entry=len(group) - entered, entered=entered,
                    lost_after_entry=entered - remaining, alive_at_end=remaining)

    by_origin = [dict(origin=k, **counts(origins[k])) for k in sorted(origins)]
    return {
        "schema": "eimf.duet.vector4.archive.v1",
        "track": "gpu",
        "execution_authority": False,
        "control_source": "experience/cuda/archive.json",
        "cpu_controls": evidence,
        "control_counts": counts([row for group in origins.values() for row in group]),
        "control_origins": by_origin,
        "gpu_replay": _published(),
        "available": ["case identity", "population at entry and end", "aggregate counters"],
        "missing": ["subject UID across decisions", "per-choice observations and all actions",
                    "individual costs and experienced feedback", "matched history and sham branches",
                    "private state before and after each choice"],
        "learning": "NOT_ASSESSED",
        "scope": "Selected CPU controls and a separate published GPU replay. No individual "
                 "capability, intervention effect, device status or independent replication.",
    }


def markdown(result):
    support = result["cpu_controls"]
    counts = result["control_counts"]
    report = result["gpu_replay"]
    return "\n".join([
        "## GPU evidence available for vector4",
        "",
        f"The {support['cases']} selected CPU control cases come from {support['founders']} "
        f"founders. {counts['entered']} cases reached the challenge and "
        f"{counts['alive_at_end']} had a living population at the end. The "
        f"{support['columns']}-column records support identity and accounting.",
        "",
        f"The separate GPU promotion report lists {report['executed_world_ticks']:,} executed "
        f"and {report['logical_world_ticks']:,} logical world ticks on {report['hardware_scope']}. "
        "These totals come from the report alone.",
        "",
        f"Learning remains unassessed. Missing evidence includes {', '.join(result['missing'])}.",
    ])
