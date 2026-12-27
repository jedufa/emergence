"""Descriptive measurements by exposure. Every origin has equal weight."""
import argparse
import json
from pathlib import Path
from statistics import mean, median
import sys

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[4]))
from examples.research.duet.experience.aperiodic import cross, garden, study


def summarize(path, crossed=None, assay=None):
    original = dict(study.decode(path, study.keys()))
    out = {}
    for arm in study.ARMS:
        panels = [original[s, arm] for s in study.SEEDS]
        sources = [p["source", 24] for p in panels]
        windows = [[p["source", i] for i in [22, 23, 24]] for p in panels]
        results = dict(
            living_sources=sum(bool(v["active"]) for v in sources),
            units=mean(v["power"]/(v["active"] or 1) for v in sources),
            depth3=mean(v["deep"]/(v["active"] or 1) for v in sources),
            reached3=sum(bool(v["first_needed"]) for v in sources),
            origins_with_probes=sum(any(v["probes"] for v in w) for w in windows),
            probe_totals={k: sum(v[k] for w in windows for v in w)
                          for k in ["probes", "favors", "avoids", "different"]},
            signed_response=mean(study.response(p) for p in panels))
        for phase in ("hard", *study.EXTRA[arm]):
            results[phase] = dict(
                survived=sum(bool(p[phase, 4]["active"]) for p in panels),
                mean_ticks=mean(sum(p[phase, i]["ticks"] for i in range(1, 5)) for p in panels))
            if phase != "hard":
                gains = [sum(p["hard", i]["ticks"]-p[phase, i]["ticks"] for i in range(1, 5))
                         for p in panels]
                results[phase]["intact_duration_difference"] = dict(
                    mean=mean(gains), median=median(gains), wins=sum(v > 0 for v in gains),
                    losses=sum(v < 0 for v in gains), ties=gains.count(0))
        out[arm] = results
    if crossed is None:
        return out
    panel = dict(cross.decode(crossed, cross.keys(), reference=original))
    standardized = {} if assay is None else dict(garden.decode(assay, panel))
    for exposure in cross.ORDER:
        panels = [panel[s, exposure] for s in study.SEEDS]
        results = dict(
            living_sources=sum(bool(p["source", 24]["active"]) for p in panels),
            agents=sum(p["source", 24]["active"] for p in panels),
            probe_totals={k: sum(p["source", i][k] for p in panels for i in [22, 23, 24])
                          for k in cross.PROBES},
            preference=float(mean(cross.response(p) for p in panels)))
        for phase in cross.ORDER:
            results[phase] = dict(
                survived=sum(bool(p[phase, 4]["active"]) for p in panels),
                mean_ticks=mean(sum(p[phase, i]["ticks"] for i in range(1, 5)) for p in panels))
        if standardized:
            for tag in garden.BACKGROUNDS:
                results[tag] = {k: float(mean(standardized[s, exposure][tag][k] for s in study.SEEDS))
                                for k in ("earlier", "recent", "preference")}
        out[exposure] = results
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("panel", type=Path)
    cli.add_argument("--cross", type=Path)
    cli.add_argument("--garden", type=Path)
    args = cli.parse_args()
    if args.garden and not args.cross:
        cli.error("--garden requires --cross")
    print(json.dumps(summarize(args.panel, args.cross, args.garden), indent=2))
