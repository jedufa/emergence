"""Calibrate repeatability of a frozen software policy over eight paired schedules."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from . import paired, protocol as q
from .census import FAMILIES, check, digest, emit, save

PANELS = {"development": (12001, 1), "held-out": (38100001, 100)}
SIZE = 8


def assess(scores):
    check(len(scores) == SIZE, "incomplete panel")
    screen = sum(row["screen"] and row["net"] for row in scores)
    margins = {name: [sum(r["deltas"][name][i] for r in scores) for i in range(2)]
               for name in ("shortcut", "scrambled", "noise")}
    passed = screen >= 6 and all(min(v) >= 26 for v in margins.values())
    first = scores[0]["screen"] and scores[0]["passes"]
    return dict(passed=passed, first=first, screen_count=screen, margins=margins)


def panel(item):
    family, start = item
    records = [paired.scenario(q.schedule(s, family)) for s in range(start, start + SIZE)]
    by_kind = {k: assess([r["results"][k] for r in records]) for k in paired.KINDS}
    return dict(family=family, start=start, records_sha256=digest(emit(records)), results=by_kind)


def run(folder, split, workers):
    check(1 <= workers <= 8, "worker range")
    folder.mkdir(exist_ok=True, parents=True)
    start, n = PANELS[split]
    result = dict(scope="synthetic control repeatability only", version="1.2", split=split,
                  schedules_per_panel=SIZE, panels_per_family=n, families={})
    with ProcessPoolExecutor(workers) as pool:
        for family in FAMILIES:
            panels = list(pool.map(panel, [(family, start + i * SIZE) for i in range(n)]))
            payload = b"".join(map(emit, panels))
            if split == "held-out":
                save(folder / f"repeat-{family}.jsonl", payload)
            counts = {}
            for k in paired.KINDS:
                cases = [p["results"][k] for p in panels]
                hits, first = (sum(r[key] for r in cases) for key in ("passed", "first"))
                positive = k in paired.controls.POSITIVE
                counts[k] = dict(positive=positive, flags=hits, coverage=len(cases), first=first,
                                 interval95=paired.controls.wilson(hits, n),
                                 target_met=(hits >= .9 * n if positive else hits <= .05 * n),
                                 missed_screen=sum(r["screen_count"] < 6 for r in cases),
                                 missed_margins={name: sum(min(r["margins"][name]) < 26 for r in cases)
                                                 for name in ("shortcut", "scrambled", "noise")})
            result["families"][family] = dict(counts=counts, panels_sha256=digest(payload))
            print(family, {k: (v["first"], v["flags"]) for k, v in counts.items()}, flush=True)
    save(folder / ("repeat-" + split + ".json"), (json.dumps(result, indent=2, sort_keys=True) + "\n").encode())
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--split", choices=PANELS, required=True)
    cli.add_argument("--workers", type=int, default=1)
    args = cli.parse_args()
    run(args.folder, args.split, args.workers)
