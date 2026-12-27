"""Replay the first observed native-row survivor from empty memory.

Python 3.10+ and g++ with C++20 on little-endian Linux. No saved state
or additional Python packages. Optionally compare a second scoring build.
"""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
if not __package__:
    sys.path.insert(0, str(REPO))
from examples.research.duet.experience.bias import study

SEED = 3310814471
INDEX = 330
ROWS = "5ebbcc0cb8292e062551599dd43b2b4d0c27038bc7d1ef9682b64f88e7ca475b"
COLUMNS = ["completed", "state_bytes", "events", "state_sha256", "events_sha256"]


def require(cond, reason):
    if not cond:
        raise ValueError(reason)


def verify(path):
    require(study.KEYS[INDEX] == SEED, "different origin schedule")
    require(sha256(path.read_bytes()).hexdigest() == ROWS, "measurement digest differs")
    list(study.decode(path, [SEED], 1))
    with path.open(newline="") as f:
        return [{k: int(v) for k, v in r.items() if k != "phase"} for r in csv.DictReader(f)]


def alternative(directory):
    # This never edits the repository. Change just the feature line in a
    # temporary copy and disable the gain correction in the replay driver.
    native = Path("engine/perf/cuda_full_evolution_v2/native")
    for folder in (Path("examples/research"), native):
        shutil.copytree(REPO/folder, directory/folder,
                        ignore=shutil.ignore_patterns("__pycache__", ".git", "*.pyc"))
    cu = directory/native/"full_evolution_v2.cu"
    old = b"features[0] = 32;"
    content = cu.read_bytes()
    require(content.count(old) == 1, "unexpected W32 feature definition")
    cu.write_bytes(content.replace(old, b"features[0] = 1;"))
    return directory/HERE.relative_to(REPO)/"bias/replay.cpp"


def ledger(directory, offsets, rows, expected_count=29):
    require(len(offsets) == expected_count, "boundary count differs")
    previous = [0, 0]
    with (directory/"states.bin").open("rb") as a, (directory/"events.bin").open("rb") as b, (
            directory/"ledger.csv").open("x", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(COLUMNS)
        for i, line in enumerate(offsets):
            ends = list(map(int, line.split()))
            require(len(ends) == 2, "invalid boundaries")
            size, length = [x-y for x, y in zip(ends, previous)]
            require(size > 0 and length >= 0 and not length % 48, "invalid tape length")
            state, events = a.read(size), b.read(length)
            require(len(state) == size and len(events) == length, "short tape")
            require(len(rows) + 1 == expected_count, "measurement count differs")
            t = rows[i-1]["start"] + rows[i-1]["ticks"] if i else 0
            births = rows[i-1]["born"] if i else 0
            alive = rows[i-1]["active"] if i else 256
            require(ends[1] == (2*births + 256 - alive)*48, "birth/death imbalance")
            writer.writerow([t, size, length//48, sha256(state).hexdigest(), sha256(events).hexdigest()])
            previous = ends
        require(not a.read(1) and not b.read(1), "trailing bytes")


def run(directory, direct=False):
    with tempfile.TemporaryDirectory() as work:
        tmp = Path(work)
        src = alternative(tmp) if direct else HERE/"bias/replay.cpp"
        exe = tmp/"replay"
        flags = ["-O2", "-ftrivial-auto-var-init=pattern"] if direct else ["-O3"]
        subprocess.run(["g++", "-std=c++20", "-fno-strict-aliasing", "-DDUET_UNITS=2",
                        *flags, src, "-o", exe], check=True)
        result = subprocess.run([exe, directory/"states.bin", directory/"events.bin"],
                                input=f"{SEED} {32 if direct else 1}\n".encode(),
                                check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        path = directory/"selected.csv"
        with path.open("xb") as f:
            f.write((",".join(study.HEADER)+"\n").encode() + result.stdout)
        rows = verify(path)
        ledger(directory, result.stderr.splitlines(), rows)
        require((directory/"ledger.csv").read_bytes() == (HERE/"bias/ledger.csv").read_bytes(),
                "state or event digest differs")
        return rows


def replay(directory, compare=False):
    print("Selected after inspection. Native W32 row, new CPU laws, no initial memory loci.")
    print("Constant input 1 instead of 32. Original reserves and all native alleles retained.")
    print("Building the simulator. One continuous path from seed", SEED, flush=True)
    rows = run(directory)
    end = rows[-1]
    for k, label in [("first_unit", "First blank unit born"),
                     ("first_descendant", "First birth to a nonfounder"),
                     ("first_path", "First connected input and action path"),
                     ("first_needed", "First path spanning at least two balances")]:
        print(f"Step {end[k]:>6,}    {label}")
    print("\n  End step     Alive   Births to date   Loci now   Depth >= 2")
    for r in rows:
        if r["start"] == 57600:
            print("  Risk rises from 144 to 384 per 1024. Same agents and state.")
        print(f"{r['start']+r['ticks']:10,} {r['active']:9} {r['born']:16,} "
              f"{r['loci_now']:10,} {r['deep']:12}")
    print("All 28 measurements and 29 state and event boundaries verified.")
    print("Longest parental path", end["generations"], "   SHA-256", ROWS)
    if compare:
        print("Verifying a direct feature edit in a temporary build.", flush=True)
        with tempfile.TemporaryDirectory() as other:
            run(Path(other), direct=True)
            for name in ("selected.csv", "states.bin", "events.bin", "ledger.csv"):
                require((directory/name).read_bytes() == (Path(other)/name).read_bytes(),
                        "alternate build differs in "+name)
        print("Both implementations match byte for byte.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, help="retain the two tapes and two CSVs in a new directory")
    cli.add_argument("--verify", action="store_true", help="also check a second scoring implementation")
    args = cli.parse_args()
    if args.out:
        args.out.mkdir(parents=True)
        replay(args.out, args.verify)
    else:
        with tempfile.TemporaryDirectory() as root:
            replay(Path(root), args.verify)
