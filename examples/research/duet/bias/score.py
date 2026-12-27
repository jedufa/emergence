"""Recompute the registered control contrasts and descriptive mechanism checks."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np

if __package__:
    from . import run
else:
    import run


CAUTIOUS = "level_-48"
CONTROLS = ("circuit", "blank", "noise_a", "noise_b", "noise_both", "cut")


def load(path, donors):
    if len(donors) != run.panel.N:
        raise ValueError("donor mask length mismatch")
    with path.open() as f:
        reader = csv.reader(f)
        if next(reader) != run.HEADER:
            raise ValueError("unexpected recipient header")
        rows = list(reader)
    if len(rows) != len(run.ARMS) * run.panel.N:
        raise ValueError("incomplete bias panel")
    for i, available in enumerate(donors):
        block = run.validate(i, rows[i*len(run.ARMS):(i+1)*len(run.ARMS)])
        by_name = {r[4]: dict(zip(run.HEADER[5:], map(int, r[5:]))) for r in block}
        if not available:
            # At −48 all cue manipulations of a missing donor must be inert.
            for arm in (CAUTIOUS, "noise_a", "noise_b", "noise_both", "cut"):
                counters = run.HEADER[5:run.HEADER.index("ctx")]
                if any(by_name[arm][k] != by_name["blank"][k] for k in counters):
                    raise ValueError("different results for blank networks")
        if any(by_name["intact"][k] != by_name["policy_uptake"][k] for k in run.panel.HEADER[27:]):
            raise ValueError("traits changed the initial policy probe")
        if any(by_name[CAUTIOUS][k] > by_name["circuit"][k] for k in ("hit0", "hit1", "hit2", "hit3")):
            raise ValueError("lowering the intercept created a new gather choice")
    return {arm: {k: np.array([int(r[j]) for r in rows[i::len(run.ARMS)]])
                  for j, k in enumerate(run.HEADER) if j >= 5}
            for i, arm in enumerate(run.ARMS)}


def effects(data):
    differences = {}
    low = data[CAUTIOUS]
    for name in CONTROLS:
        other = data[name]
        differences[f"survival_vs_{name}"] = ((low["alive"] > 0).astype(int)
                                              - (other["alive"] > 0).astype(int))
        differences[f"breeders_vs_{name}"] = low["breeders"] - other["breeders"]
    return differences


def table(arm, r, mask):
    """Average counts over origins, pool shares over the relevant observations."""
    x = {k: v[mask] for k, v in r.items()}

    def fraction(num, den):
        return num / den if den else ""

    def total(*keys):
        return sum(x[k].sum() for k in keys)

    gathered = total("ggg", "ggb", "gbg", "gbb")
    consumed = total("good", "bad")
    out = dict(arm=arm, n=len(x["alive"]), survivors=np.sum(x["alive"] > 0),
               at_capacity=np.sum(x["alive"] == 512),
               latest_tick=x["ticks"].max(), late_active=np.sum(x["late_breeders"] > 0))
    for k in ("births", "breeders", "late_births", "late_breeders", "good", "bad", "earned", "lost"):
        out[k] = x[k].mean()
    out.update(net=(x["earned"] - x["lost"]).mean(), rest=total("rest") / total("decisions"),
               gathering=gathered / total("decisions"), spoiled=fraction(total("bad"), consumed),
               amount_per_nonempty=fraction(total("earned", "lost"), consumed),
               net_per_decision=(total("earned") - total("lost")) / total("decisions"),
               net_positive=np.sum(x["earned"] > x["lost"]))
    for label in ("gg", "gb", "bg", "bb"):
        out["field_" + label] = fraction(total("g" + label), total(label))
    out["field_unsafe"] = fraction(total("ggb", "gbg", "gbb"), total("gb", "bg", "bb"))
    for k in ("hit0", "hit1", "hit2", "hit3", "joint"):
        out["probe_" + k] = fraction(total(k), total("ctx"))
    out["probe_unsafe"] = fraction(total("hit1", "hit2", "hit3"), 3 * total("ctx"))
    return out


def report(locked, output, target):
    donors = run.panel.load(locked)["hard"]["alive"] > 0
    data = load(output / "hosts.csv", donors)
    if target == "effects":
        records = run.panel.summarize(effects(data), seed=88231, draws=20000)
    else:
        records = [table(name, r, mask) for mask in (np.ones_like(donors), donors)
                   for name, r in data.items()]
    writer = csv.DictWriter(sys.stdout, list(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("locked", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--table", action="store_true", help="show mechanism summaries instead of bounds")
    args = p.parse_args()
    report(args.locked, args.output, "table" if args.table else "effects")
