"""Generate the frozen 256-key forecast panel with the original paid CPU driver."""
import argparse
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import sys
import zipfile

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[6]))
from examples.research.duet.experience.headroom.from_birth import run
from examples.research.duet.experience.headroom.from_birth.repeat import panel as repeat

SEEDS = [3800000047 + 19739*i for i in range(256)]
CASES = [(s, "move") for s in SEEDS]
CONTROLS = CASES[::64]
FUTURES = [3820000039 + 17383*i for i in range(4)]
require = run.require


def check_keys(archive=None):
    seen = set(run.SEEDS + repeat.SEEDS + FUTURES)
    seen.update(3860000059 + 9791*i for i in range(1024))

    def add(src):
        reader = csv.reader(src)
        cols = [i for i, label in enumerate(next(reader, []))
                if set(label.split("_")) & {"seed", "field", "origin", "next", "future", "key"}]
        if cols:
            for row in reader:
                seen.update(int(row[j]) for j in cols if j < len(row) and row[j].isdigit())

    base = HERE.parents[2]
    for path in base.rglob("*.csv"):
        if HERE not in path.parents:
            with path.open(newline="") as src:
                add(src)
    if archive:
        hashes = json.loads((base/"OPPORTUNITY_MEASUREMENTS.json").read_text())["sha256"]
        with zipfile.ZipFile(archive) as files:
            for name, digest in hashes.items():
                if name.endswith(".csv"):
                    raw = files.read("data/" + name)
                    require(sha256(raw).hexdigest() == digest, "archive " + name)
                    add(StringIO(raw.decode("utf-8")))
    require(len(set(SEEDS)) == len(SEEDS) == 256 and not seen.intersection(SEEDS), "seed collision")
    print("Distinct from", len(seen), "prior and concurrent keys or identifiers", flush=True)


def simulate(root, jobs):
    root.mkdir()
    run.panel(root/"main", jobs, 7, CASES)
    run.panel(root/"alternate", min(jobs, 4), 7, CONTROLS, True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("raw", type=Path, nargs="?", help="generate into a new directory, omit to check keys only")
    cli.add_argument("--archive", type=Path, help="earlier How Memory Evolved evidence ZIP")
    cli.add_argument("--jobs", type=int, default=1, choices=range(1, 8))
    args = cli.parse_args()
    check_keys(args.archive)
    if args.raw:
        simulate(args.raw, args.jobs)
