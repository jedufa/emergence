"""Recompute the standardized decision contrasts from the cross-over assay."""
import argparse
import csv
from fractions import Fraction
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[4]))
from examples.research.duet.experience.aperiodic import study

HEADER = "seed exposure native agents contexts pp pn np nn".split()
BACKGROUNDS = ("own", "fixed")


def validate(key, rows, active):
    if len(rows) != len(BACKGROUNDS):
        raise ValueError("incomplete assay")
    scores = {}
    for background, row in zip(BACKGROUNDS, rows):
        if len(row) != len(HEADER) or row[:3] != [str(key[0]), key[1], background]:
            raise ValueError("incorrect assay order")
        agents, n, pp, pn, np, nn = map(int, row[3:])
        if not (0 <= agents == active <= 512 and n == 48*agents
                and 0 <= min(pp, pn, np, nn) <= max(pp, pn, np, nn) <= n):
            raise ValueError("invalid assay counts")
        a = Fraction(pp+pn-np-nn, 2*n or 1)
        b = Fraction(pp+np-pn-nn, 2*n or 1)
        scores[background] = dict(earlier=a, recent=b, preference=a-b)
    return scores


def decode(path, panel):
    with path.open(newline="") as stream:
        reader = csv.reader(stream)
        if next(reader, None) != HEADER:
            raise ValueError("incorrect assay header")
        for key in panel:
            rows = [next(reader, []) for _ in BACKGROUNDS]
            yield key, validate(key, rows, panel[key]["source", 24]["active"])
        if next(reader, None) is not None:
            raise ValueError("trailing data")


def contrasts(first, second):
    a, b = first["own"], second["own"]
    c, d = first["fixed"], second["fixed"]
    return dict(preference_shift=b["preference"]-a["preference"],
                earlier_preference=b["preference"], recent_preference=-a["preference"],
                earlier_gain=b["earlier"], recent_gain=a["recent"],
                fixed_shift=d["preference"]-c["preference"],
                fixed_earlier_gain=d["earlier"], fixed_recent_gain=c["recent"])


def effects(path, panel):
    d = dict(decode(path, panel))
    rows = [contrasts(d[s, "one"], d[s, "two"]) for s in study.SEEDS]
    for label in rows[0]:
        points = [row[label] for row in rows]
        wins = sum(x > 0 for x in points)
        losses = sum(x < 0 for x in points)
        p = study.exact(wins, losses)
        yield dict(test=label, n=len(points), mean=float(sum(points)/len(points)),
                   wins=wins, losses=losses, ties=len(points)-wins-losses,
                   exact_p=p, family_p=min(1., p*len(rows[0])))


if __name__ == "__main__":
    from examples.research.duet.experience.aperiodic import cross
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("assay", type=Path)
    cli.add_argument("--against", type=Path, required=True, help="cross-over panel")
    args = cli.parse_args()
    base = dict(cross.decode(args.against, cross.keys()))
    table = list(effects(args.assay, base))
    writer = csv.DictWriter(sys.stdout, fieldnames=table[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(table)
