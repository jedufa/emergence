"""Summarize checkpoints and within-seed contrasts from the W32 rest ledger."""
import argparse
import csv
from pathlib import Path
from statistics import mean, median
import sys

if __package__:
    from . import run
else:
    import run


def load(path):
    groups = {(start, minimum, credit, stop): []
              for start, minimum, credit in run.CONDITIONS for stop in run.STOPS}
    with path.open() as f:
        reader = csv.reader(f)
        if next(reader) != run.HEADER:
            raise ValueError("unexpected ledger header")
        for i in range(run.N):
            for condition in run.CONDITIONS:
                rows = [next(reader, []) for _ in run.STOPS]
                run.validate((run.seed(i), *condition), rows)
                for stop, row in zip(run.STOPS, rows):
                    groups[(*condition, stop)].append(dict(zip(run.HEADER[5:], map(int, row[5:]))))
        if next(reader, None) is not None:
            raise ValueError("extra ledger rows")
    return groups


def summarize(groups):
    for (start, minimum, credit, stop), rows in groups.items():
        extinct = [r["ticks"] for r in rows if not r["alive"]]
        summary = dict(founders=start, minimum=minimum, credit=credit, checkpoint=stop, n=len(rows),
                       survived=len(rows)-len(extinct), at_capacity=sum(r["alive"] == 512 for r in rows),
                       last_extinction=max(extinct, default=""), median_observed=median(r["ticks"] for r in rows))
        summary.update({k: mean(r[k] for r in rows) for k in run.HEADER[6:]})
        yield summary


def contrasts(groups):
    for start in ("native", "60"):
        for (min_a, credit_a), (min_b, credit_b) in [
            ((30, 60), (30, 80)), ((30, 60), (31, 60)), ((30, 80), (31, 80)),
            ((60, 60), (61, 60)), ((60, 80), (61, 80)),
        ]:
            rows_a = groups[start, min_a, credit_a, 3600]
            rows_b = groups[start, min_b, credit_b, 3600]
            for metric in ("ticks", "births", "breeders", "twice", "exhausted", "depth", "reused_zero"):
                diffs = [a[metric]-b[metric] for a, b in zip(rows_a, rows_b)]
                yield dict(founders=start, minimum_a=min_a, credit_a=credit_a, minimum_b=min_b,
                           credit_b=credit_b, metric=metric, n=len(diffs), mean=mean(diffs),
                           median=median(diffs), positive=sum(x > 0 for x in diffs),
                           tied=diffs.count(0), negative=sum(x < 0 for x in diffs))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ledger", type=Path)
    p.add_argument("--contrasts", action="store_true", help="paired differences instead of means")
    args = p.parse_args()
    groups = load(args.ledger)
    rows = list(contrasts(groups) if args.contrasts else summarize(groups))
    writer = csv.DictWriter(sys.stdout, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
