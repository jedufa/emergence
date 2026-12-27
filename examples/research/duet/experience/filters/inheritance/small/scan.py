"""Recompute the small-edit screen from one archived or replayed source."""
import argparse
import csv
from hashlib import sha256
from io import StringIO
from itertools import product
from pathlib import Path
import subprocess
import sys
import tempfile
import zlib

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[6]))
from examples.research.duet.experience.filters import analyze as a
from examples.research.duet.experience.origin_link.trace import require

SOURCE = "abd39bf5f4a7ebd30e2951685c7ebb69e1ffbac1539fd6e517c56326fcdd6c94"
CLASSES = [f"single_{s}_{d}" for s in "AB" for d in range(1, 7)] + [
    "pair_AA", "pair_AB_same_index", "pair_AB_other", "pair_BB"]
FIELDS = ["tried", "matched", "first_error_l1_sum", "first_error_peak", "max_passed_prefix"]


def counts(pair):
    """Independent enumeration sizes from per-address degrees."""
    by_side = [v for n, v in pair]
    sizes = [sum((-3 <= x - d) + (x + d <= 3) for x in side)
             for side in by_side for d in range(1, 7)]
    left, right = [[1 + int(abs(x) < 3) for x in side] for side in by_side]

    def same(d):
        return (sum(d)**2 - sum(x*x for x in d)) // 2

    both = sum(x*y for x, y in zip(left, right))
    return sizes + [same(left), both, sum(left)*sum(right) - both, same(right)]


def probes():
    for x, y, z in product((1, 26, 30, 34, 1023), repeat=3):
        yield (x, y, z, y, y, y)
    for x, y in ((1, 1023), (1023, 1), (1023, 1023), (30, 30), (26, 34), (34, 26),
                 (1, 1), (1023, 30)):
        yield (x, y)*3


def expected(g, n, joint, h):
    """Imposed vectors from semantic loci, independently of native code."""
    values = list(a.t.reconstruct(g, n, h))
    values[2] = a.t.reconstruct(g, n, (h[1], *h[1:]))[2]
    if joint:
        values[1] *= -1
    return [96 * sum(a.sign(v)*g["motor", i, k] for i, v in enumerate(values)) for k in range(7)]


def inputs(path):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != SOURCE:
        raw = zlib.decompress(raw)
    require(sha256(raw).hexdigest() == SOURCE, "unexpected uncompressed recording")
    agents = a.census(raw, 57600, 512)
    jobs = {}
    wire = StringIO()
    for uid, (pair, state, age, history) in sorted(agents.items()):
        g = a.t.express([a.t.Material(n, dict(zip(a.t.layout(n), v, strict=True)), {})
                         for n, v in pair])
        units = a.unroll(g, len(state), history)
        require(tuple(u.actual for u in units) == state, "hidden state mismatch")
        masks = [sum(1 << i for i, u in enumerate(units) if u.gain and u.oriented == label)
                 for label in (a.GAP, a.reverse(a.RISE), a.RISE)]
        print(uid, age, *(x for n, v in pair for x in (n, *v)), *history, *state, *masks, file=wire)
        if masks[0]:
            require(masks in ([4, 2, 0], [4, 0, 0]), "unexpected focal pattern")
            for h in probes():
                print(*h, *expected(g, len(state), masks[1], h), file=wire)
            jobs[uid] = ("joint" if masks[1] else "gap_only", age, pair, counts(pair))
    require(len(jobs) == 192 and sum(k[0] == "joint" for k in jobs.values()) == 191, "wrong census")
    return wire.getvalue(), jobs


def render(columns, rows):
    buf = StringIO()
    out = csv.writer(buf, lineterminator="\n")
    out.writerow(columns)
    out.writerows(rows)
    return buf.getvalue().encode()


def summarize(jobs, lines):
    classes = {}
    matches = []
    for line in lines.splitlines():
        key, *values = line.split()
        uid, group, *data = map(int, values)
        require(uid in jobs and 0 <= group < len(CLASSES), "unexpected case")
        if key == "match":
            require(len(data) == 6, "bad match record")
            matches.append([uid, CLASSES[group], *data])
            continue
        require(key == "class" and (uid, group) not in classes, "duplicate or unknown class")
        tried, hits, total, peak, longest = data
        require(tried == jobs[uid][3][group] and 0 <= hits <= tried, "enumeration mismatch")
        require(0 <= longest <= 133 and (longest == 133) == bool(hits), "match mismatch")
        require(total >= max(peak, (tried - hits)*96) and peak >= 0, "residual mismatch")
        classes[uid, group] = data
    require(len(classes) == len(jobs)*len(CLASSES), "incomplete screen")
    require(sum(v[1] for v in classes.values()) == len(matches), "missing match details")

    def aggregate(block):
        return [sum(col) if i < 3 else max(col) for i, col in enumerate(zip(*block, strict=True))]

    by_class, by_uid = [], []
    for label in ("joint", "gap_only"):
        for j, name in enumerate(CLASSES):
            by_class.append([label, name, *aggregate([classes[u, j] for u in jobs if jobs[u][0] == label])])
    for uid, (label, age, pair, _) in jobs.items():
        for name, indices in (("single", range(12)), ("pair", range(12, 16))):
            by_uid.append([uid, label, age, pair[0][0], pair[1][0], name,
                           *aggregate([classes[uid, i] for i in indices])])
    return {"classes.csv": render(["group", "edit", *FIELDS], by_class),
            "carriers.csv": render(["uid", "group", "age", "width_A", "width_B", "edit", *FIELDS], by_uid),
            "matches.csv": render(["uid", "edit", "copy_1", "index_1", "delta_1",
                                   "copy_2", "index_2", "delta_2"], matches)}


def run(source, out=None):
    wire, jobs = inputs(source)
    with tempfile.TemporaryDirectory() as work:
        exe = Path(work)/"scan"
        subprocess.run(["g++", "-std=c++20", "-O3", "-Wall", "-Wextra", "-Werror",
                        HERE/"scan.cpp", "-o", exe], check=True)
        result = subprocess.run([exe], input=wire, text=True, stdout=subprocess.PIPE, check=True)
    records = summarize(jobs, result.stdout)
    if out:
        out.mkdir(parents=True)
    for name, raw in records.items():
        if out:
            (out/name).write_bytes(raw)
        else:
            require((HERE/name).read_bytes() == raw, "different table "+name)
        print(name, sha256(raw).hexdigest())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path, help="4082144908.source.z or its decompressed bytes")
    cli.add_argument("--out", type=Path, help="write to a new directory instead of verifying")
    args = cli.parse_args()
    run(args.source, args.out)
