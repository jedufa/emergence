"""Count expressed comparators in transplanted founders, before recipient selection."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import subprocess
import sys
import tempfile

if __package__:
    from .. import pair
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import pair

HEADER = ["seed", "host", "founder", "donor", "exact_mask",
          *(f"copy{h}_{j}" for h in range(2) for j in range(36))]
LEVELS = ("128", "224", "288", "320", "352", "384")
FEATURES = ("opposed output direct contrast gain loss no_feedback exact exact_direct "
            "exact_contrast exact_gain exact_loss exact_positive exact_negative").split()


def describe(weights, i):
    """Classify one hidden unit using sums across both chromosome copies."""
    a, b = weights[i], weights[3+i]
    if not b or a != -b:
        return set()
    features = {"opposed"}
    radius = sum(abs(v) for v in weights[6+3*i:9+3*i])
    readout = weights[15+i::3]
    rest, gather = readout[0], readout[5]
    if any(readout):
        features.add("output")
    if rest or gather:
        features.add("direct")
    if gather != rest:
        features.update(("contrast", "gain" if (gather-rest)*b > 0 else "loss"))
    if not radius:
        features.add("no_feedback")
    if abs(b) > radius:
        features.add("exact")
        features.add("exact_positive" if b > 0 else "exact_negative")
        features.update("exact_"+k for k in ("direct", "contrast", "gain", "loss") if k in features)
    return features


def census(key, alive, rows):
    """Assign one vote per recipient founder, including duplicate donor draws."""
    if len(rows) != 256 or not 0 <= alive <= 512:
        raise ValueError("invalid transplant census")
    donors = {}
    counts, units = Counter(), Counter()
    seen = set()
    for row in rows:
        if len(row) != len(HEADER):
            raise ValueError("unexpected chromosome layout")
        seed, host, uid, donor, mask, *coeff = map(int, row)
        if ((seed, host) != key[:2] or uid in seen or not 1 <= uid <= 256
                or donor < 0 or bool(donor) != bool(alive) or max(map(abs, coeff)) > 3
                or (not donor and any(coeff))):
            raise ValueError("invalid founder")
        if donor and donors.setdefault(donor, coeff) != coeff:
            raise ValueError("one donor produced conflicting copies")
        seen.add(uid)
        weights = [a+b for a, b in zip(coeff[:36], coeff[36:])]
        found = [describe(weights, i) for i in range(3)]
        if mask != sum(1 << i for i in range(3) if "exact" in found[i]):
            raise ValueError("exact comparator disagrees with controller")
        counts.update(set().union(*found))
        for flags in found:
            units.update(flags)
    if len(donors) > alive:
        raise ValueError("more distinct donors than source survivors")
    result = dict(seed=key[0], host=key[1], source_alive=alive, sampled_donors=len(donors))
    result.update({k: counts[k] for k in FEATURES})
    result.update({"units_"+k: units[k] for k in FEATURES})
    return result


def keys(dev):
    if dev:
        return [(1050000013+2111*i, 1060000019+2179*i, 8, 8) for i in range(4)]
    return [pair.seeds(i) for i in range(pair.N)]


def replay(root, jobs, dev):
    root.mkdir(parents=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        exe = Path(tmp).resolve() / "observe"
        subprocess.run(pair.screen.FLAGS + [Path(__file__).with_suffix(".cpp"), "-o", exe], check=True)

        def one(key):
            out = subprocess.check_output([exe], input=f"{key[0]} {key[1]}\n", text=True)
            block = list(csv.reader(out.splitlines()))
            return block[:6], block[6:]

        with (root/"sources.csv").open("x", newline="") as f, \
                (root/"founders.csv").open("x", newline="") as g, ThreadPoolExecutor(jobs) as pool:
            src, dst = (csv.writer(x, lineterminator="\n") for x in (f, g))
            src.writerow(pair.HEADER)
            dst.writerow(HEADER)
            for original, recipients in pool.map(one, keys(dev)):
                src.writerows(original)
                dst.writerows(recipients)
                f.flush()
                g.flush()


def summarize(root, dev, reference):
    schedule = keys(dev)
    with (root/"sources.csv").open() as f, (root/"founders.csv").open() as g:
        src, dst = csv.reader(f), csv.reader(g)
        if next(src, None) != pair.HEADER or next(dst, None) != HEADER:
            raise ValueError("unexpected header")
        rows = list(src)
        if len(rows) != 6*len(schedule):
            raise ValueError("incomplete source runs")
        if reference:
            if dev:
                raise ValueError("pair.csv verification requires the full panel")
            pair.load(reference)
            with reference.open() as p:
                expected = [r for r in csv.reader(p) if r[4] in pair.STAGES[:6]]
            if rows != expected:
                raise ValueError("replayed source records differ from pair.csv")
        origins = []
        for i, key in enumerate(schedule):
            batch = rows[6*i:6*i+6]
            pair.validate(key, batch, ["2_"+v for v in LEVELS])
            recipients = [next(dst, []) for _ in range(256)]
            origins.append(census(key, int(batch[-1][5]), recipients))
        if next(dst, None) is not None:
            raise ValueError("unexpected extra founders")
    with (root/"origins.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(origins[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(origins)
    print("feature,origins,majorities,founders,units")
    for k in FEATURES:
        print(k, sum(x[k] > 0 for x in origins), sum(x[k] > 128 for x in origins),
              sum(x[k] for x in origins), sum(x["units_"+k] for x in origins), sep=",")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--jobs", type=int, default=2, choices=(1, 2, 3))
    p.add_argument("--development", action="store_true")
    p.add_argument("--read", action="store_true", help="summarize the existing replay")
    p.add_argument("--check", type=Path, help="verify all six stages against the full pair.csv")
    args = p.parse_args()
    if not args.read:
        replay(args.root, args.jobs, args.development)
    summarize(args.root, args.development, args.check)
