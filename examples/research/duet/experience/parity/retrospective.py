"""Audit first-payment records and summarize by host and measurement window."""
import argparse
from collections import Counter
import csv
from pathlib import Path

if __package__:
    from . import replay
else:
    import replay


class Earnings:
    def __init__(self):
        self.events = Counter()
        self.hist = {k: Counter() for k in ("signed_food", "net", "age", "good", "bad")}

    def add(self, values):
        uid, born, paid, age, good, bad, earned, lost, actions, movement, signed, net, post = values
        if (paid-born != age or not 1 <= age <= 511 or not 0 <= good+bad <= actions < age
                or min(values[:10]) < 0 or not good <= earned <= 7*good
                or not bad <= lost <= 7*bad or signed != earned-lost
                or net != signed-actions-movement or post != net+15):
            raise ValueError(f"{uid} age, harvest or energy mismatch")
        for key, x in zip(self.hist, (signed, net, age, good, bad)):
            self.hist[key][x] += 1

    def close(self, counts):
        births, first, repeated, prior, reused, alive = counts
        if (min(counts) < 0 or alive > 512 or first > births or reused > births
                or first != self.hist["net"].total() or first+repeated+prior != 2*births):
            raise ValueError("first payments disagree with window totals")
        self.events.update(dict(zip(replay.ledger.WINDOWS[4:], counts)))

    def combine(self, other):
        self.events.update(other.events)
        for k in self.hist:
            self.hist[k].update(other.hist[k])

    def summary(self):
        out = dict(self.events)
        n = out["first"]
        for k, hist in self.hist.items():
            ordered = sorted(hist.items())

            def rank(i):
                seen = 0
                for value, count in ordered:
                    seen += count
                    if seen > i:
                        return value
                return None

            out[k+"_median"] = (rank((n-1)//2)+rank(n//2))/2 if n else None
            if k in ("signed_food", "net", "age"):
                out[k+"_min"] = rank(0)
                out[k+"_p05"] = rank((n-1)//20)
                out[k+"_p95"] = rank((n-1)*19//20)
            if k in ("signed_food", "net"):
                out[k+"_zero_or_less"] = sum(count for x, count in ordered if x <= 0)
                out[k+"_one"] = hist[1]
                for floor in (15, 30):
                    out[f"{k}_ge{floor}"] = sum(count for x, count in ordered if x >= floor)
        return out


def summaries(panel, root):
    order = [(mode, start) for mode in ("own", "ongoing") for start in (0, 1800)]
    pools = {cell: Earnings() for cell in order}
    for i, (key, expected) in enumerate(replay.records(panel)):
        path = root/f"origin-{i:02}.csv"
        replay.verify(path, expected)
        seen = set()
        cell, sequence = Earnings(), iter(order)
        window = next(sequence)
        with path.open() as f:
            for row in csv.reader(f):
                if row[0] not in ("first", "window"):
                    continue
                mode, start = row[3], int(row[4])
                if row[1:3] != key[:2] or (mode, start) != window:
                    raise ValueError(f"{path} unexpected host or interval")
                values = list(map(int, row[5:]))
                if row[0] == "first":
                    uid, born, paid = values[:3]
                    if (mode, uid) in seen or not start <= born < paid < (7200 if start else 1800):
                        raise ValueError(f"{path} duplicate or out-of-window ID {uid}")
                    seen.add((mode, uid))
                    cell.add(values)
                else:
                    cell.close(values)
                    pools[window].combine(cell)
                    yield dict(seed=key[0], host=key[1], mode=mode, start=start, **cell.summary())
                    window = next(sequence, None)
                    cell = Earnings()
        if window is not None:
            raise ValueError(f"{path} missing payments")
    for (mode, start), cell in pools.items():
        yield dict(seed="all", host="all", mode=mode, start=start, **cell.summary())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", type=Path)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    rows = list(summaries(args.panel, args.root))
    with (args.root/"payments.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("Matched 960 original stage rows and reconciled",
          sum(r["first"] for r in rows if r["seed"] == "all"), "first payments.")
