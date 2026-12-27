"""One development panel of level-only feedback and matched controls."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile

if __package__:
    from .. import screen
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import screen

MODELS = "change change_bias silent bias native centered coarse fine raw".split()
TRAIN = "128 224 288 320 352 384".split()
TEST = "own blind zero immediate delayed iid".split()
KEYS = [k for k in screen.cases() if k[2:] == (8, 8)]
HEADER = ["reading"] + screen.HEADER


def validate(model, i, rows):
    screen.validate(KEYS[i], rows, TRAIN + TEST)
    for row in rows:
        stage = row[4]
        q = dict(zip(screen.HEADER[5:], map(int, row[5:])))
        limit = 2400 if stage in TRAIN else 3600
        if (q["ticks"] > limit or (q["alive"] and q["ticks"] != limit)
                or q["decisions"] > 512*q["ticks"] or 2*q["births"] > q["decisions"]
                or (stage in TEST and q["mutations"])):
            raise ValueError(f"{model} invalid counts at {stage}")
    by = {r[4]: r[5:] for r in rows}
    if model in ("silent", "bias") and (by["own"] != by["blind"] or by["own"] != by["delayed"]):
        raise ValueError("constant-input control changed")
    if model in ("change", "silent") and by["blind"] != by["zero"]:
        raise ValueError("unexpected bias in no-bias control")
    if by["384"][0] == "0" and any(by[k] != by["own"] for k in TEST[:-1]):
        raise ValueError("blank fallback response")


def run(path, jobs):
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "screen"
        subprocess.run(screen.FLAGS + [Path(__file__).with_name("screen.cpp"), "-o", exe], check=True)

        def one(task):
            model, i = task
            data = subprocess.check_output([exe], input=f"{i} {MODELS.index(model)}\n", text=True)
            rows = list(csv.reader(data.splitlines()))
            validate(model, i, rows)
            return [[model] + r for r in rows]

        tasks = [(m, i) for m in MODELS for i in range(len(KEYS))]
        with path.open("x", newline="") as f, ThreadPoolExecutor(jobs) as pool:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(HEADER)
            for block in pool.map(one, tasks):
                writer.writerows(block)
                f.flush()


def load(path):
    with path.open() as f:
        reader = csv.reader(f)
        if next(reader) != HEADER:
            raise ValueError("unexpected header")
        data = {}
        for m in MODELS:
            for i, key in enumerate(KEYS):
                rows = [next(reader, []) for _ in TRAIN + TEST]
                if not all(r and r[0] == m for r in rows):
                    raise ValueError("missing or misplaced case")
                rows = [r[1:] for r in rows]
                validate(m, i, rows)
                for r in rows:
                    data[m, key[0], r[4]] = dict(zip(screen.HEADER[5:], map(int, r[5:])))
        if next(reader, None) is not None:
            raise ValueError("trailing records")
    return data


def verify(data, path, smoke):
    """Match the source ladder or the original 3,600-tick rehearsal."""
    seen = set()
    with path.open() as f:
        for r in csv.DictReader(f):
            seed = int(r["seed"])
            if int(r["length"]) != 8 or int(r["mu"]) != 8:
                continue
            if not smoke and r["stage"] != "evolve":
                continue
            stage = r["stage"] if smoke else r["level"]
            if stage not in TRAIN + [k for k in TEST if k != "zero"]:
                continue
            q = data["change", seed, stage]
            if ((seed, stage) in seen or int(r["host"]) != dict(k[:2] for k in KEYS)[seed]
                    or any(v != int(r[k]) for k, v in q.items())):
                raise ValueError(f"mismatch at {seed} {stage}")
            seen.add((seed, stage))
    want = {(key[0], stage) for key in (KEYS[:2] if smoke else KEYS)
            for stage in (TRAIN + [k for k in TEST if k != "zero"] if smoke else TRAIN)}
    if seen != want:
        raise ValueError("missing reference counters")
    print(f"Matched {len(seen)} records in {path.name}", file=sys.stderr)


def summary(data):
    print("reading,stage,surviving,mean_breeders,breeders_0,breeders_1,breeders_2,breeders_3")
    for model in MODELS:
        for stage in TRAIN + TEST:
            rows = [data[model, k[0], stage] for k in KEYS]
            counts = [x["breeders"] for x in rows]
            print(model, stage, sum(x["alive"] > 0 for x in rows),
                  statistics.mean(counts), *counts, sep=",")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--score-only", action="store_true")
    p.add_argument("--jobs", type=int, default=2, choices=(1, 2))
    p.add_argument("--ladder", type=Path)
    p.add_argument("--smoke", type=Path)
    args = p.parse_args()
    if not args.score_only:
        run(args.output, args.jobs)
    data = load(args.output)
    if args.ladder:
        verify(data, args.ladder, False)
    if args.smoke:
        verify(data, args.smoke, True)
    summary(data)
