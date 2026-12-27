"""Find target circuits before challenge in all three historical origin panels.

Run from repository root with the path to the data folder of the How Memory
Evolved evidence archive. The CSV on stdout retains all starts. No challenge
measurements or endpoint snapshots enter the census.
"""
import argparse
from collections import Counter
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import sys
import zlib

if not __package__:
    sys.path.insert(0,str(Path.cwd()))
from examples.research.duet.experience.filters import analyze as a
from examples.research.duet.experience.opening import follow
from examples.research.duet.experience.origin_link import cohort, forecast, validation
from examples.research.duet.experience.origin_link.trace import require, sign

METRICS = ("gap", "gap_fall", "gap_fall_only", "gap_either", "prefix_either", "signed_prefix", "exact_prefix")


def flags(g, units):
    """Match individual carriers once even if they have repeated outputs."""
    oriented = {u.oriented for u in units if u.gain}
    gap = a.GAP in oriented
    fall = a.reverse(a.RISE)
    joint = gap and fall in oriented
    either = joint or (gap and a.RISE in oriented)
    sole = joint and a.RISE not in oriented
    prefix = (len(units) >= 3 and units[1].gain != 0 and units[2].gain != 0
              and units[1].oriented in (fall, a.RISE) and units[2].oriented == a.GAP)
    signed = prefix and units[1].oriented == fall
    exact = signed and all(g["input", i] > 0 for i in range(3))
    if prefix:
        # A three-node ordered graph must then have these three links.
        x, y, z = [sign(g["input", i]) for i in range(3)]
        edges = tuple(sign(g["edge", i, j]) for i, j in ((1, 0), (2, 0), (2, 1)))
        require(x*y*z != 0 and edges == (-x*y, -x*z, y*z), "unexpected triangle")
    require(exact <= signed <= joint <= either <= gap, "invalid inclusion")
    require(signed <= prefix <= either and sole <= joint, "bad polarity")
    return (gap, joint, sole, either, prefix, signed, exact)


def census(data):
    receipt = Path(a.__file__).resolve().parents[1] / "OPPORTUNITY_MEASUREMENTS.json"
    hashes = json.loads(receipt.read_text())["sha256"]

    def read(name):
        blob = (data/name).read_bytes()
        require(sha256(blob).hexdigest() == hashes[name], "receipt mismatch for "+name)
        return blob

    for batch, folder, seeds, arms in (
        ("original", "opening/fresh", follow.SEEDS, follow.ARMS),
        ("repeat", "origin_link/validation", validation.SEEDS, ("S2400",)),
        ("forecast", "origin_link/forecast", forecast.SEEDS, ("S2400",)),
    ):
        panel = csv.DictReader(StringIO(read(folder+"/panel.csv").decode()))
        require(panel.fieldnames == follow.HEADER, "panel header")
        rows = (r for r in panel if r["phase"] == "source" and r["part"] == "24")
        for seed in seeds:
            for arm in arms:
                r = next(rows)
                require(int(r["seed"]) == seed and (r["arm"], int(r["duration"])) == follow.config(arm),
                        "panel identity")
                living, deep = int(r["active"]), int(r["deep"])
                row = dict(batch=batch, arm=arm, seed=seed, living=living, deep=deep)
                if not living:
                    require(not deep, "nonempty depth")
                    yield dict(**row, status="absent", frame="", **dict.fromkeys(METRICS, ""))
                    continue
                require(int(r["start"])+int(r["ticks"]) == 57600, "early source")
                name = (f"origin_link/cohort/cases/{seed}_{arm}/source.z" if batch == "original"
                        else f"{folder}/snapshots/{seed}.source.z")
                if name not in hashes:
                    # Any oriented C-A needs an active three-reading path.
                    require(batch == "original" and not deep, "required frame missing")
                    yield dict(**row, status="no_depth", frame="", **dict.fromkeys(METRICS, 0))
                    continue
                raw = zlib.decompress(read(name))
                agents = a.census(raw, 57600, living)
                counts = Counter()
                depth = 0
                for pair, state, age, history in agents.values():
                    g = a.t.express([a.t.Material(n, dict(zip(a.t.layout(n), v, strict=True)), {})
                                     for n, v in pair])
                    units = a.unroll(g, len(state), history)
                    require(tuple(u.actual for u in units) == state, "hidden state mismatch")
                    depth += cohort.deep(g, len(state))
                    counts.update(dict(zip(METRICS, flags(g, units), strict=True)))
                require(depth == deep and counts["gap"] <= depth, "bad depth")
                yield dict(**row, status="snapshot", frame=sha256(raw).hexdigest(), **counts)
        require(next(rows, None) is None, "unexpected origin")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    records = list(census(cli.parse_args().data))
    out = csv.DictWriter(sys.stdout, fieldnames=records[0], lineterminator="\n")
    out.writeheader()
    out.writerows(records)
