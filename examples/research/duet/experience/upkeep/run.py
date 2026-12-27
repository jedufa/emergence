"""Simulate empty-start worlds, optionally with a second implementation of the fee."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
if not __package__:
    sys.path.insert(0, str(REPO))
from examples.research.duet.experience.growth.pilot import OUTPUT

KEYS = [3710000007 + 17713*i for i in range(48)]
ARMS = ("free", "own128", "pool128", "own32", "pool32")
HEADER = ("""seed arm phase part start first_unit first_deep exposure squared billed paid payer_width
empty_payers audited switches to_food to_rest other wins losses credit regret parents siblings
related third_paths zero_width at_cap """ + OUTPUT).split()


def schedule(arm, solo=False):
    branches = [] if solo else ["short"] + (["zero", "third"] if arm.startswith("own") else [])
    return ([("source", i) for i in range(1, 25)] +
            [(n, i) for n in branches + ["hard"] for i in range(1, 5)])


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def build(tmp, direct=False):
    src = HERE/"world.cpp"
    flags = ["-O3"]
    if direct:
        native = Path("engine/perf/cuda_full_evolution_v2/native")
        for d in (Path("examples/research"), native):
            shutil.copytree(REPO/d, tmp/d, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        cu = tmp/native/"full_evolution_v2.cu"
        blob = cu.read_bytes()
        line = b"int next_energy = static_cast<int>(energy[slot]) - 1;"
        require(blob.count(line) == 1, "unexpected energy law")
        cu.write_bytes(blob.replace(line, line[:-1]+b" - direct_fee[slot];"))
        src = tmp/src.relative_to(REPO)
        flags = ["-O2", "-DUPKEEP_DIRECT", "-ftrivial-auto-var-init=pattern"]
    exe = tmp/"world"
    subprocess.run(["g++", "-std=c++20", "-fno-strict-aliasing", "-DDUET_UNITS=2",
                    *flags, src, "-o", exe], check=True)
    return exe


def run(path, jobs, one=None, arm="own128", direct=False):
    start = time.monotonic()
    keys = [(s,a) for s in KEYS for a in ARMS] if one is None else [(KEYS[one],arm)]
    solo = one is not None
    with tempfile.TemporaryDirectory() as work:
        exe = build(Path(work),direct)

        def episode(key):
            seed, name = key
            result = subprocess.check_output([exe], text=True, input=f"{seed} {name} {int(solo)}\n")
            rows = list(csv.reader(result.splitlines()))
            spec = schedule(name,solo)
            require(len(spec)==len(rows), "short trajectory")
            for r,(phase,part) in zip(rows,spec):
                require(len(r)==len(HEADER) and r[:4]==[str(seed),name,phase,str(part)], "identity or order")
            return rows

        with path.open("x", newline="") as out, ThreadPoolExecutor(jobs) as pool:
            writer = csv.writer(out, lineterminator="\n")
            writer.writerow(HEADER)
            for i, rows in enumerate(pool.map(episode,keys),1):
                writer.writerows(rows)
                out.flush()
                if not i%5 or i==len(keys):
                    print(f"{i}/{len(keys)} in {time.monotonic()-start:.1f}s", flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--jobs", type=int, default=2, choices=range(1,17))
    cli.add_argument("--one", choices=range(len(KEYS)), type=int, metavar="INDEX")
    cli.add_argument("--arm", choices=ARMS, default="own128")
    cli.add_argument("--direct", action="store_true")
    args = cli.parse_args()
    run(args.output,args.jobs,args.one,args.arm,args.direct)
