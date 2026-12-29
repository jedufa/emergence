"""Recompute paired duration and birth differences from the no_new archive."""
import csv
import hashlib
import io
import json
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[5]))
from examples.research.duet.experience.origin_link.no_new import verify as original

PAIRS = (("frozen", "third"), ("fourth", "third"), ("frozen", "fourth"))
METRICS = ("ticks", "births", "decisions")
GROUPS = ("early", "both_die", "left_only", "right_only", "both_live")


def require(ok, label):
    if not ok:
        raise ValueError(label)


def rebuild(folder=original.DATA):
    """Regenerate the observations, keeping only audited branch-level fields."""
    compact = original.audit.join(folder, original.HEADER)
    files = original.analysis(compact, (folder / "control.csv").read_bytes(),
                              states=(folder / "states.csv").read_bytes())
    for name, blob in files.items():
        require(blob == (folder / name).read_bytes(), "changed archive " + name)
    return files["branches.csv"]


def load(blob):
    source = csv.DictReader(io.StringIO(blob.decode()))
    sample = []
    for seed in original.run.SEEDS:
        branches = {}
        for phase in original.run.PHASES:
            row = next(source, None)
            require(row and row["phase"] == phase and int(row["seed"]) == seed,
                    "changed origin or phase")
            branches[phase] = {k: int(v) for k, v in row.items() if k != "phase"}
        arms = [branches[k] for k in original.run.FROZEN]
        start = branches["source"]["end"]
        for arm in arms:
            require(arm["entered"] == start and all(arm[k] >= 0 for k in METRICS),
                    "inconsistent entry")
            require((0 < arm["ticks"] <= 14400 if start else
                     all(arm[k] == 0 for k in (*METRICS, "end"))), "exposure")
            require(arm["end"] == 0 or arm["ticks"] == 14400, "short survivor")
            require(not any(arm[k] for k in original.run.MUTATION), "mutation")
        sample.append(branches)
    require(next(source, None) is None, "additional origin")
    return sample


def group(left, right):
    if not left["entered"]:
        return "early"
    if left["end"]:
        return "both_live" if right["end"] else "left_only"
    return "right_only" if right["end"] else "both_die"


def stats(values):
    total = sum(values)
    pos = sum(x > 0 for x in values)
    neg = sum(x < 0 for x in values)
    return dict(total=total, greater=pos, equal=len(values) - pos - neg, less=neg,
                median=median(values) if values else None,
                omit_one=[total-max(values), total-min(values)] if values else None)


def measure(records, a, b):
    return dict(count=len(records), **{k: stats([r[a][k] - r[b][k] for r in records])
                                       for k in METRICS})


def report(blob):
    records = load(blob)
    entered = [r for r in records if r["frozen"]["entered"]]
    common = [r for r in entered if all(not r[k]["end"] for k in original.run.FROZEN)]
    out = dict(archive_sha256=hashlib.sha256(blob).hexdigest(),
               assignments=len(records), entrants=len(entered), common_deaths=len(common),
               exposure={}, differences={})
    for arm in ("third", "fourth"):
        observed = [r[arm] for r in entered]
        exposure = {k: sum(r[k] > 0 for r in observed)
                    for k in ("eligible_age", "unequal_readings", "altered")}
        windows = [sum(r["first_different"] == i for r in observed) for i in range(5)]
        require(sum(windows) == len(entered), "bad window")
        exposure.update(no_aggregate_difference=windows[0], first_window=windows[1:])
        out["exposure"][arm] = exposure
    for a, b in PAIRS:
        groups = {k: measure([r for r in records if group(r[a], r[b]) == k], a, b)
                  for k in GROUPS}
        total = measure(records, a, b)
        require(sum(x["count"] for x in groups.values()) == len(records), "partition")
        for k in METRICS:
            for field in ("total", "greater", "equal", "less"):
                require(sum(x[k][field] for x in groups.values()) == total[k][field],
                        "difference does not recompose")
        out["differences"][a + "_minus_" + b] = dict(
            **groups, all_assigned=total, all_three_die=measure(common, a, b))
    return out


if __name__ == "__main__":
    print(json.dumps(report(rebuild()), sort_keys=True, indent=2))
