"""Condition on one evolved population and vary only the future site-risk seed."""
import argparse
import csv
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
if __package__:
    from ..unforced.study import CASE, OUTPUT, exact
else:
    sys.path.insert(0, str(HERE.parent/"unforced"))
    from study import CASE, OUTPUT, exact

HEADER = "weather mode keep part start".split() + OUTPUT.split()
WEATHER = [3120000013+3217*i for i in range(32)]
ARMS = [(m, k) for k in range(1, 7) for m in ("repeat", "zero")
        if m == "repeat" or k in (2, 3)]
CONTRASTS = [("repeat", k+1, "repeat", k) for k in range(1, 6)] + [
    ("repeat", 6, "repeat", 2), ("repeat", 6, "repeat", 3),
    ("zero", 3, "zero", 2), ("repeat", 6, "zero", 2), ("repeat", 6, "zero", 3),
]


def schedule():
    for part in range(1, 25):
        yield CASE, "source", 6, part
    for seed in [CASE] + WEATHER:
        for mode, keep in ARMS:
            for part in range(1, 5):
                yield seed, mode, keep, part


def load(path):
    data = {}
    with path.open(newline="") as f:
        reader = csv.reader(f)
        if next(reader, None) != HEADER:
            raise ValueError("header mismatch")
        for key in schedule():
            r = next(reader, [])
            if len(r) != len(HEADER) or r[:4] != list(map(str, key)):
                raise ValueError("incorrect identity or row order")
            seed, mode, keep, part = key
            v = dict(zip(HEADER[4:], map(int, r[4:])))
            source = mode == "source"
            old = (data[seed, mode, keep, part-1] if part > 1 else
                   None if source else data[CASE, "source", 6, 24])
            start = old["start"]+old["ticks"] if old else 0
            limit = 2400 if source else 3600
            t, a = v["ticks"], v["active"]
            if not (min(v.values()) >= 0 and v["start"] == start and t <= limit
                    and bool(t) == bool(old["active"] if old else 256)
                    and (not a or t == limit) and a <= 512
                    and t <= v["decisions"] <= 512*t and v["altered"] <= v["decisions"]
                    and v["breeders"] <= v["births"] and v["deep"] <= v["wide"] <= a
                    and (not v["altered"] if keep == 6 else not v["checks"])
                    and (t or not any(map(int, r[5:])))):
                raise ValueError("inconsistent readout")
            data[key] = v
        if next(reader, None) is not None:
            raise ValueError("trailing data")
    return data


def run(path):
    with tempfile.TemporaryDirectory() as work, path.open("x", newline="") as out:
        exe = Path(work)/"world"
        subprocess.run(["g++", "-std=c++20", "-fno-strict-aliasing", "-O3",
                        "-DDUET_UNITS=2", HERE/"world.cpp", "-o", exe], check=True)
        csv.writer(out, lineterminator="\n").writerow(HEADER)
        out.flush()
        seeds = " ".join(map(str, [CASE, CASE] + WEATHER))
        subprocess.run([exe], input=seeds+"\n", text=True, stdout=out, check=True)


def effects(data):
    def live(s, m, k):
        return data[s, m, k, 4]["active"] > 0
    table = []
    for m, k, other, j in CONTRASTS:
        v = [(live(s, m, k), live(s, other, j)) for s in WEATHER]
        wins, losses = v.count((True, False)), v.count((False, True))
        p = exact(wins, losses)
        table.append(dict(first=m+str(k), second=other+str(j), n=len(v),
                          first_survive=sum(a for a, _ in v), second_survive=sum(b for _, b in v),
                          wins=wins, losses=losses, ties=len(v)-wins-losses,
                          exact_p=p, family_p=min(1., p*len(CONTRASTS))))
    return table


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if not args.check:
        run(args.output)
    table = effects(load(args.output))
    writer = csv.DictWriter(sys.stdout, table[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(table)
