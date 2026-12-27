"""Generate paired storage-price histories without changing the engine or the original driver."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import zipfile

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[6]))
from examples.research.duet.experience.headroom.from_birth.forecast import panel as previous

run, require, labels = previous.run, previous.require, previous.repeat.labels
SEEDS = [3920000071 + 19763*i for i in range(256)]
ARMS = {"cheap": SEEDS, "standard": SEEDS[::4]}
CONTROLS = SEEDS[::64]
DENOMINATOR = {"cheap": 256, "standard": 128}
ORIGINAL = "ac1c2d24cda327cc5b285bf2c2b0641cadb949e34995b9196adf8866fae13ab9"


def cases(seeds):
    return [(s, "move") for s in seeds]


def check_keys(archive=None):
    seen = set(run.SEEDS + previous.repeat.SEEDS + previous.SEEDS + previous.FUTURES)

    def add(src):
        records = csv.reader(src)
        cols = [i for i, label in enumerate(next(records, []))
                if set(label.split("_")) & {"seed", "field", "origin", "next", "future", "key"}]
        if cols:
            for row in records:
                seen.update(int(row[j]) for j in cols if j < len(row) and row[j].isdigit())

    base = HERE.parents[2]
    for path in base.rglob("*.csv"):
        if HERE not in path.parents:
            with path.open(newline="") as src:
                add(src)
    if archive:
        hashes = json.loads((base/"OPPORTUNITY_MEASUREMENTS.json").read_text())["sha256"]
        rows = 0
        with zipfile.ZipFile(archive) as files:
            for name, digest in hashes.items():
                if name.endswith(".csv"):
                    raw = files.read("data/" + name)
                    require(sha256(raw).hexdigest() == digest, "archive " + name)
                    add(StringIO(raw.decode("utf-8")))
                    rows += 1
        print("Verified historical CSVs", rows, flush=True)
    require(len(set(SEEDS)) == len(SEEDS) == 256 and not seen.intersection(SEEDS), "seed collision")
    print("Distinct from", len(seen), "prior and concurrent keys or identifiers", flush=True)


def source(price):
    original = (run.HERE/"world.cpp").read_bytes()
    require(sha256(original).hexdigest() == ORIGINAL, "changed upstream driver")
    denom = DENOMINATOR[price]
    text = original.decode()
    for before, after in (("bill{128,false}", f"bill{{{denom},false}}"),
                          ("&127u", f"&{denom-1}u")):
        require(text.count(before) == 1, "unexpected driver")
        text = text.replace(before, after)
    return text.encode()


def compile_driver(work, price, alternative):
    if price == "standard":
        source(price)
        return run.build(work, alternative)
    cpp = work/"world.cpp"
    cpp.write_bytes(source(price))
    exe = work/"world"
    flags = ["-O2", "-ftrivial-auto-var-init=pattern"] if alternative else ["-O3"]
    subprocess.run(["g++", "-std=c++20", "-fno-strict-aliasing", "-DDUET_UNITS=2",
                    *flags, "-I", run.HERE, cpp, "-o", exe], check=True)
    return exe


def group(raw, price, jobs, alternative=False, resume=False):
    stage = "alternate" if alternative else "main"
    out = raw/price/stage
    out.mkdir(parents=True, exist_ok=resume)
    members = cases(CONTROLS if alternative else ARMS[price])
    require({x.name for x in out.iterdir()} <= set(map(labels, members)), "unexpected partial files")
    remaining = [k for k in members if not (out/labels(k)).exists()]
    if not remaining:
        return
    start = time.monotonic()
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(jobs) as pool:
        exe = compile_driver(Path(work), price, alternative)

        def one(case):
            rows = run.execute(exe, 7, case)
            path = Path(work)/labels(case)
            with path.open("x", newline="") as stream:
                writer = csv.writer(stream, lineterminator="\n")
                writer.writerow(run.HEADER)
                writer.writerows(rows)
            with (out/labels(case)).open("xb") as target:
                target.write(path.read_bytes())

        for i, _ in enumerate(pool.map(one, remaining), 1):
            print(price, stage, f"{i}/{len(remaining)} in {time.monotonic()-start:.1f}s", flush=True)


def simulate(raw, jobs, resume):
    raw.mkdir(exist_ok=resume)
    require({x.name for x in raw.iterdir()} <= set(ARMS), "unexpected prices")
    for alt in (False, True):
        for price in ARMS:
            group(raw, price, jobs, alt, resume)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("raw", type=Path, nargs="?", help="generate under this directory, omit for key check")
    cli.add_argument("--archive", type=Path, help="earlier How Memory Evolved evidence ZIP")
    cli.add_argument("--jobs", type=int, default=1, choices=range(1, 17))
    cli.add_argument("--resume", action="store_true", help="skip already written cases from an interrupted run")
    args = cli.parse_args()
    check_keys(args.archive)
    for name in ARMS:
        print(name, "driver SHA-256", sha256(source(name)).hexdigest(), flush=True)
    if args.raw:
        simulate(args.raw, args.jobs, args.resume)
