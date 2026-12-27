"""Run the fixed establishment screen. Compile every change in a disposable tree."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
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
from examples.research.duet.experience.upkeep import analyze as a

SEEDS = [4120000019 + 10313*i for i in range(256)]
TYPES = ("paired", "independent")
DURATIONS = (0, 512, 2400)
CHECKS = SEEDS[::32]
DIAG = ("""rich adjacent rest with_gather eligible mutual first_birth first_gathers
           spent hurt old overlap resting mixed gathering forage_plus forage_minus
           forage_zero parent_fees checked gather_parents""").split()
STANDARD = "duration first_grand grand two".split() + a.HEADER
HEADER = ["prefix"] + DIAG + STANDARD


def replace(path, text, before, after):
    if text.count(before) != 1:
        raise ValueError(f"{path} expected a unique location for {before!r}")
    return text.replace(before, after)


def patch(path, alt):
    """Alter only the predicate read by mate choice, preserving factual actions elsewhere."""
    s = path.read_text()
    if not alt:
        # Normalize eligibility for the mate predicate only. Keep the true action
        # on the kernel tape for effects, accounting and observations.
        old = "choose_min_uid_mate(row, slot, action_get, minimum_energy)"
        s = replace(path, s, old, """choose_min_uid_mate(row, slot, [&](int j) {
                const int act = action_get(j);
                return act == 5 && tick < gate::duration ? 0 : act;
            }, minimum_energy)""")
    else:
        for index in ("slot", "static_cast<int>(candidate)"):
            expr = f"action_get({index})"
            s = replace(path, s, f"{expr} != 0 ||",
                        f"!gate::allowed({expr}, field<std::uint64_t>(row, kHeaderOffset)[kNextAbsoluteTick]) ||")
    place = """    for (int slot = 0; slot < kCapacity; ++slot) {
        const int mate = site_winner_slots[slot];"""
    s = replace(path, s, place,
                "    gate::observe(row, tick, action_get, site_winner_slots, minimum_energy);\n"+place)
    place = "    energy[slot] = clamp_i16(next_energy);"
    s = replace(path, s, place, """    gate::meter(slot, next_energy, action,
        action>=1 && action<=4 ? movement_debit(row, slot, science_world_control) : 0,
        realized_intake[slot]);
""" + place)
    place = "    if (next_energy <= 0 || next_health <= 0 || static_cast<int>(age[slot]) > lifespan) {"
    s = replace(path, s, place, place+"""
        gate::death(ids[slot], next_energy<=0, next_health<=0,
                    static_cast<int>(age[slot]) > lifespan);""")
    path.write_text(s)


def build(root, mode="main", source=HERE/"world.cpp", *, customize=None):
    a.require(mode in ("main","clean","alt"), "invalid build")
    exe = root/mode
    flags = ["-O3"]
    if mode == "clean":
        flags.append("-DOPENING_CLEAN")
    else:
        if mode == "alt":
            flags = ["-O2", "-ftrivial-auto-var-init=pattern"]
        tmp = root/(mode+"-source")
        native = Path("engine/perf/cuda_full_evolution_v2/native")
        for d in (Path("examples/research"), native):
            shutil.copytree(REPO/d, tmp/d, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        patch(tmp/native/"full_evolution_v2.cu",mode=="alt")
        level = tmp/HERE.parent.relative_to(REPO)/"level/study.hpp"
        level.write_text(replace(level, level.read_text(), "&& actions[p]==0);",
                         "&& gate::allowed(actions[p], w.header()[kNextAbsoluteTick]-1));"))
        if customize is not None:
            customize(tmp/native/"full_evolution_v2.cu", level, tmp/HERE.relative_to(REPO), mode=="alt")
        source = tmp/source.relative_to(REPO)
    subprocess.run(["g++", "-std=c++20", "-fno-strict-aliasing", "-DDUET_UNITS=2",
                    *flags, source, "-o", exe], check=True)
    return exe


def execute(exe, key, clean=False):
    seed, layout = key
    with tempfile.TemporaryDirectory() as work:
        path = Path(work)/"prefix"
        saved = None
        for duration in ((0,) if clean else DURATIONS):
            raw = subprocess.check_output([exe, path], text=True, input=f"{seed} {layout} {duration}\n")
            rows = list(csv.reader(raw.splitlines()))
            a.require(len(rows)==2, "stages")
            if not clean:
                prefix = path.read_bytes()
                a.require(len(prefix)>=265472, "no native snapshot")
                if duration==512:
                    saved = prefix
                if duration==2400:
                    a.require(saved==prefix, "opening prefixes differ")
                digest = sha256(prefix).hexdigest()
            for row in rows:
                a.require(len(row)==len(STANDARD)+(0 if clean else len(DIAG)), "short row")
                yield row if clean else [digest, *row]


def write(exe, path, seeds, jobs=2, clean=False):
    cases = [(s, name) for s in seeds for name in TYPES]
    start = time.monotonic()
    with path.open("x", newline="") as out, ThreadPoolExecutor(jobs) as pool:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(STANDARD if clean else HEADER)
        for i, rows in enumerate(pool.map(lambda key:list(execute(exe,key,clean)),cases),1):
            writer.writerows(rows)
            out.flush()
            if i%16==0 or i==len(cases):
                print(path.name, i, "/", len(cases), f"{time.monotonic()-start:.1f}s", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--jobs", type=int, default=2)
    cli.add_argument("--checks",action="store_true",help="unmodified and alternate builds for eight fixed seeds")
    cli.add_argument("--one",type=int,choices=range(len(SEEDS)),metavar="INDEX")
    args = cli.parse_args()
    if args.jobs<1 or args.checks and args.one is not None:
        cli.error("Use positive jobs and select at most one mode")
    with tempfile.TemporaryDirectory() as tmp:
        if args.checks:
            for mode in ("clean","alt"):
                write(build(Path(tmp),mode),args.out/(mode+".csv"),CHECKS,args.jobs,mode=="clean")
        else:
            keys = SEEDS if args.one is None else [SEEDS[args.one]]
            write(build(Path(tmp)), args.out, keys, args.jobs)


if __name__=="__main__":
    main()
