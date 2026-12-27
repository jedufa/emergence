"""Recompute the archived W32 timing analyses with the Python standard library.

No simulation, compiler or test runner is invoked. The calendar export has
aggregate counts only. Check its recorded digest and arithmetic without
claiming to regenerate the underlying site histories.
"""
import argparse
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
from examples.research.duet.experience.aperiodic import (
    cross, describe, duration, garden, parts, replay, study, transfer,
)

# Bind the measured inputs as well as checking their internal consistency.
MEASURED = {
    "panel.csv": "93bd44fa56ff13652ddb70bb4c153b1f90b3561757d7311985f56c31bdd3ee9c",
    "cross.csv": "f9bf0c37a128639d32bc202ba11cc44119f64dc518b21a57fbe419f0e22a2a9e",
    "cross-garden.csv": "125251b1fa23f816bdd867141c64db4e418929348c06b857b98ab49e25ab4081",
    "duration.csv": "21a81e7c5607125bd256af830147547cb4c35132e78964851d1b0431c5f64025",
    "transfer.csv": "8231c2871105206a227605db03537d1a8bd1eb3e45dbe77f0c3c1e9a0efe473c",
    "parts.csv": "7d6b87ef718489937157cb8f2a7cb4a97cbda0fe7bf610a348e8cd8b623e77f4",
    "calendar.csv": "cfc0cd11ab1dd5e5bf50f95f28fc4baa84c03485961dd589989cb95b970aba94",
    "selected.csv": replay.DIGEST,
}


def table(path, rows):
    rows = list(rows)
    stream = StringIO()
    writer = csv.DictWriter(stream, rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    if path.read_bytes() != stream.getvalue().encode():
        raise ValueError(f"{path.name} differs from recomputed results")


def calendar(path):
    names = ("mild_one", "mild_two", "continuing_two", "fresh_one", "fresh_two")
    total = 0
    with path.open(newline="") as stream:
        for name, row in zip(names, csv.DictReader(stream), strict=True):
            ticks = 57600 if name.startswith("mild") else 14400
            n, bad, even = (int(row[k]) for k in ("observations", "spoiled", "even"))
            if not (row["phase"] == name and n == len(study.SEEDS)*16*ticks
                    and 0 <= even <= bad <= n and float(row["risk"]) == bad/n
                    and float(row["even_minus_odd"]) == 2*(2*even-bad)/n):
                raise ValueError("invalid site-calendar summary")
            total += n
    return total


def replays(root, primary, crossover):
    repeat = dict(study.decode(root/"panel_repeat.csv", study.keys()[:2]))
    if any(v != primary[key] for key, v in repeat.items()):
        raise ValueError("first-origin reruns diverge")
    solo = dict(study.decode(root/"selected.csv", [replay.KEY], solo=True))[replay.KEY]
    key = study.SEEDS[0], "two"
    later = dict(cross.decode(root/"solo_two.csv", [key], future="two", reference=primary))[key]
    for path, full in [(solo, primary[replay.KEY]), (later, crossover[key])]:
        if any(row != full[k] for k, row in path.items()):
            raise ValueError("unbranched rerun diverges")
    return sum(map(len, repeat.values())) + len(solo) + len(later)


def selection(crossover, standardized, restored):
    # The transfer and component assays both use the same selected source.
    def alive(seed, arm, future):
        return crossover[seed, arm][future, 4]["active"] > 0

    reciprocal = [s for s in study.SEEDS if all(
        alive(s, a, b) == (a == b) for a in cross.ORDER for b in cross.ORDER)]
    if reciprocal != [transfer.SEED]:
        raise ValueError("the designated reciprocal survivor was not recovered")
    for i, arm in enumerate(cross.ORDER):
        key = transfer.SEED, arm
        source = crossover[key]
        if source["source", 24]["active"] != 512:
            raise ValueError("transfer source is not full")
        for r in restored:
            if r["recipient"] != arm or r["treatment"] != "self":
                continue
            for phase in cross.ORDER:
                if (r[phase+"_alive"] != source[phase, 4]["active"]
                        or r[phase+"_ticks"] != sum(source[phase, k]["ticks"] for k in range(1, 5))):
                    raise ValueError("self transfer disagrees with original future")
        if float(standardized[key]["fixed"]["preference"]) != parts_preference(i):
            raise ValueError("component assay has a different starting preference")


def parts_preference(i):
    _, pn, np, _ = parts.REFERENCE[i]
    return (pn-np)/(512*48)


def verify(root: Path):
    root = Path(root)
    digests = {name: sha256((root/name).read_bytes()).hexdigest() for name in MEASURED}
    for name in MEASURED:
        if digests[name] != MEASURED[name]:
            raise ValueError(f"{name} differs from the measured input")
    first, crossed, common = root/"panel.csv", root/"cross.csv", root/"cross-garden.csv"
    primary = dict(study.decode(first, study.keys()))
    crossover = dict(cross.decode(crossed, cross.keys(), reference=primary))
    standardized = dict(garden.decode(common, crossover))
    restored = list(transfer.summarize(root/"transfer.csv"))
    selection(crossover, standardized, restored)

    tables = {"effects.csv": study.effects(first),
              "cross-effects.csv": cross.effects(crossed, primary),
              "garden-effects.csv": garden.effects(common, crossover),
              "transfer-summary.csv": restored}
    for name, rows in tables.items():
        table(root/name, rows)
    summaries = {"descriptive.json": describe.summarize(first, crossed, common),
                 "parts.json": parts.summarize(root/"parts.csv"),
                 "duration.json": duration.summarize(root/"duration.csv")}
    for name, obj in summaries.items():
        if (root/name).read_bytes() != (json.dumps(obj, indent=2)+"\n").encode():
            raise ValueError(f"{name} differs from recomputed results")

    repeated = replays(root, primary, crossover)
    for name in (*tables, *summaries, "panel_repeat.csv", "solo_two.csv"):
        digests[name] = sha256((root/name).read_bytes()).hexdigest()
    fresh = {seed for seed, _ in duration.CASES}
    if fresh.intersection(study.SEEDS) or len(fresh) != len(duration.CASES):
        raise ValueError("duration origins overlap")
    scores = [cross.contrasts(crossover[s, "one"], crossover[s, "two"]) for s in study.SEEDS]
    return {
        "paired_origins": len(study.SEEDS),
        "fresh_origins": len(fresh),
        "repeat_windows": repeated,
        "calendar_site_ticks": calendar(root/"calendar.csv"),
        "preference_shift_positive": sum(r["preference_shift"] > 0 for r in scores),
        "preference_reversed": sum(r["older_two"] > 0 and r["newer_one"] > 0 for r in scores),
        "transfer_seed": transfer.SEED,
        "duration_flag": summaries["duration.json"]["tests"]["flag"],
        "sha256": dict(sorted(digests.items())),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    print(json.dumps(verify(cli.parse_args().folder), indent=2, sort_keys=True))
