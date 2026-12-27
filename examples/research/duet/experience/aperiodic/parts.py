"""Equal-width controller decomposition on the selected transfer pair only."""
import argparse
import csv
from fractions import Fraction
import json
from pathlib import Path
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
HEADER = "group shuffle hidden motor width agents older recent pp pn np nn".split()
REFERENCE = ((19608, 824, 17008, 856), (8392, 16648, 4296, 14792))


def schedule():
    for group in ("full", "kept"):
        for i in [0, 1]:
            yield group, 0, i, i
    for k in range(1, 5):
        for h in [0, 1]:
            for m in [0, 1]:
                yield "mixed", k, h, m


def decode(path):
    blocks = {}
    with path.open(newline="") as stream:
        reader = csv.reader(stream)
        if next(reader, None) != HEADER:
            raise ValueError("invalid parts header")
        for key in schedule():
            group, k, h, m = key
            block = []
            for width in range(7):
                row = next(reader, [])
                if len(row) != len(HEADER) or row[:5] != list(map(str, (*key, width))):
                    raise ValueError("invalid identity or order")
                a, older, recent, *g = map(int, row[5:])
                if not (0 <= a <= 512 and 0 <= min(older, recent) <= max(older, recent) <= 12*a
                        and 0 <= min(g) <= max(g) <= 48*a
                        and (width >= 3 or not older) and (width >= 2 or not recent)
                        and abs(g[0]-g[2])+abs(g[1]-g[3]) <= 8*older
                        and abs(g[0]-g[1])+abs(g[2]-g[3]) <= 8*recent):
                    raise ValueError("invalid sign or action counts")
                if group == "kept" and a != min(blocks["full", 0, i, i][width][0] for i in (0, 1)):
                    raise ValueError("unequal width support")
                if group == "mixed" and (a, older, recent) != blocks["kept", 0, h, h][width][:3]:
                    raise ValueError("a motor edit changed hidden signs")
                block.append((a, older, recent, *g))
            totals = tuple(map(sum, zip(*block)))
            if group == "full" and (totals[0] != 512 or totals[3:] != REFERENCE[h]):
                raise ValueError("full panel differs from standardized assay")
            if not totals[0]:
                raise ValueError("empty common support")
            blocks[key] = block
        if next(reader, None) is not None:
            raise ValueError("trailing data")
    return blocks


def summarize(path):
    blocks = decode(path)

    def totals(key):
        return tuple(map(sum, zip(*blocks[key])))

    def preference(key):
        n, older, recent, pp, pn, np, nn = totals(key)
        return Fraction(pn-np, 48*n)

    result = {}
    for group in ("full", "kept"):
        summary = {}
        for i, label in enumerate(["A", "B"]):
            key = group, 0, i, i
            n, older, recent, *_ = totals(key)
            summary[label] = dict(agents=n, widths=[row[0] for row in blocks[key]],
                                  preference=float(preference(key)),
                                  earlier_signs=older/(12*n), recent_signs=recent/(12*n))
        result[group] = summary
    rows = []
    for k in range(1, 5):
        aa, ab, ba, bb = [preference(("mixed", k, h, m)) for h in [0, 1] for m in [0, 1]]
        hidden = ((ba-aa)+(bb-ab))/2
        motor = ((ab-aa)+(bb-ba))/2
        values = dict(aa=aa, ab=ab, ba=ba, bb=bb, hidden=hidden, motor=motor,
                      interaction=bb-ba-ab+aa)
        rows.append(dict(shuffle=k, **{key: float(v) for key, v in values.items()}))
    result.update(mixed=rows,
                  by_hidden=all(r["aa"] < 0 and r["ab"] < 0 and r["ba"] > 0 and r["bb"] > 0 for r in rows),
                  by_motor=all(r["aa"] < 0 and r["ba"] < 0 and r["ab"] > 0 and r["bb"] > 0 for r in rows))
    return result


def run(path):
    with tempfile.TemporaryDirectory() as work, path.open("xb") as stream:
        exe = Path(work)/"parts"
        subprocess.run(["g++", "-std=c++20", "-fno-strict-aliasing", "-O3",
                        "-DDUET_UNITS=2", HERE/"parts.cpp", "-o", exe], check=True)
        stream.write((",".join(HEADER)+"\n").encode())
        stream.write(subprocess.check_output([exe]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if not args.check:
        run(args.output)
    print(json.dumps(summarize(args.output), indent=2))
