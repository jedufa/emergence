"""Repeat the independent 2,400-step opening under the primary and supplementary inheritance rules."""
import argparse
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
from examples.research.duet.experience.opening import run as screen

require = screen.a.require
SEEDS = [4180000033 + 11027*i for i in range(256)]
ARMS = ("founder","whole","mix","linked","native","memory","early","late","full")
COMPONENTS = ("policy","trait","mirror")
ALL = ARMS + COMPONENTS
OLD = screen.SEEDS[::16]
CHECKS = SEEDS[::32]
PRIOR = "e115653bc622bb53b36db0ed8f4dfbabdc04b5227d443198509ada076d04cc56"
OBS = ("first_rest first_two rest_two first_closed closed_two "
       "policy_hits trait_hits mosaic novel rest_novel").split()
HEADER = ["rule","state", *OBS, *screen.HEADER]


def build(root, alt=False, *, customize=None):
    """Reuse the opening predicate. Only split native and extra mutation flags."""
    tmp = root/"sources"
    native = Path("engine/perf/cuda_full_evolution_v2/native")
    for d in (Path("examples/research"), native):
        shutil.copytree(REPO/d, tmp/d, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    cu = tmp/native/"full_evolution_v2.cu"
    screen.patch(cu,alt)
    text = cu.read_text()
    if not alt:
        # Keep the native address, parents and mutation step. Gate the
        # draw itself according to which class of loci can be edited.
        start = "if ((capability_mask & kMutation) != 0u) {\n                const uint2 mutation ="
        text = screen.replace(cu,text,start,
            "if ((capability_mask & kMutation) != 0u &&\n"
            "                (linked_locus < kPolicyLoci ? assembly::edit_policy : assembly::edit_traits)) {\n"
            "                const uint2 mutation =")
    else:
        # Alternate implementation takes the draw but suppresses its
        # application, including the native edit counters.
        start = "if ((draw & 0xffffu) >= mutation_threshold) {"
        text = screen.replace(cu,text,start,
            "if (linked_locus < kPolicyLoci && !assembly::edit_policy) return false;\n"
            "    if (linked_locus >= kPolicyLoci && !assembly::edit_traits) return false;\n"
            "    "+start)
    cu.write_text(text)
    study = tmp/HERE.parent.relative_to(REPO)
    level = study/"level/study.hpp"
    level.write_text(screen.replace(level, level.read_text(), "&& actions[p]==0);",
                     "&& gate::allowed(actions[p], w.header()[kNextAbsoluteTick]-1));"))
    play = study/"growth/field.hpp"
    play.write_text(screen.replace(play, play.read_text(),
                    "mutate ? memory::mask : (memory::mask & ~kMutation)", "assembly::native_mask"))
    flags = ["-O2", "-ftrivial-auto-var-init=pattern"] if alt else ["-O3"]
    if customize:
        flags.extend(customize(cu,alt))
    exe = root/"assembly"
    subprocess.run(["g++", "-std=c++20", "-fno-strict-aliasing", "-DDUET_UNITS=2",
                    *flags, study/"assembly/world.cpp", "-o", exe],check=True)
    return exe


def execute(exe, seed, arm, extra=()):
    with tempfile.TemporaryDirectory() as work:
        path = Path(work)/"prefix"
        raw = subprocess.check_output([exe,path], text=True, input=f"{seed} {arm}\n")
        rows = list(csv.reader(raw.splitlines()))
        require(len(rows)==2, "short run")
        def digest(name):
            data = name.read_bytes()
            require(len(data)>=265472,"short state")
            return sha256(data).hexdigest()
        prefix = digest(path)
        result = []
        for i,row in enumerate(rows,1):
            require(len(row)==len(HEADER)+len(extra)-3,"short observation")
            n = len(OBS)+len(extra)
            result.append([arm, digest(Path(str(path)+str(i))), *row[:n],prefix,*row[n:]])
        return result


def compare_prior(rows):
    projected = [screen.HEADER,*[r[-len(screen.HEADER):] for r in rows]]
    value = sha256("".join(",".join(rec)+"\n" for rec in projected).encode()).hexdigest()
    require(value==PRIOR,"independent opening replay differs")


def write(exe,path,seeds,arms,extra=()):
    start = time.monotonic()
    with path.open("x",newline="") as out:
        writer=csv.writer(out,lineterminator="\n")
        writer.writerow([*HEADER[:2],*extra,*HEADER[2:]])
        for i,seed in enumerate(seeds,1):
            results={arm:execute(exe,seed,arm,extra) for arm in arms}
            if "early" in results:
                for x,y in (("early","full"),("late","mix")):
                    require(results[x][0][1:]==results[y][0][1:],"opening mismatch")
            for rows in results.values():
                writer.writerows(rows)
            out.flush()
            if i%8==0 or i==len(seeds):
                print(path.name,i,"/",len(seeds),f"{time.monotonic()-start:.1f}s",flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    group=cli.add_mutually_exclusive_group()
    group.add_argument("--alternate", action="store_true")
    group.add_argument("--components", action="store_true")
    group.add_argument("--one", type=int, choices=range(len(SEEDS)), metavar="INDEX")
    args=cli.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory() as work:
        exe=build(Path(work),args.alternate)
        if args.alternate:
            write(exe,args.out/"alt.csv",CHECKS,ALL)
        elif args.components:
            write(exe,args.out/"components.csv",SEEDS,COMPONENTS)
        elif args.one is not None:
            write(exe,args.out/("one-"+str(args.one)+".csv"),[SEEDS[args.one]],ALL)
        else:
            prior=args.out/"prior.csv"
            write(exe,prior,OLD,["full"])
            with prior.open(newline="") as src:
                compare_prior(list(csv.reader(src))[1:])
            print("Prior windows and 512-step digests match.",flush=True)
            write(exe,args.out/"panel.csv",SEEDS,ARMS)


if __name__=="__main__":
    main()
