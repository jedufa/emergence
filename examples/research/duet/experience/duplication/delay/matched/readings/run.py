"""Replay signed harvest entrants and their sixteen CPU challenges under two builds."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import fcntl
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import sys
import subprocess
import time

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[7]))
from examples.research.duet.experience.duplication.delay.matched import audit as previous, study
from examples.research.duet.experience.duplication.delay.matched.readings import instrument

native, a, check = study.native, study.a, study.check
FOCAL = (1687442348, 1687619363, 1687701970, 1687843582, 1687867184)
EARLIER = 1647796272
INPUTS = {"matched": (previous.DATA, "2f9d8c3cff700ed856fb8eaac32ec1531a9934170c2d28798fd27c26560e42f0"),
          "earlier": (study.ARCHIVE, "9cadf0cc6b72c65e5e24f8fa7069d10078b4f7b66f9fb13e7e0d4b216f3c450e")}
HEADER = ("source", "seed", "field", "flat", "replace", *a.MEASURES, "state_sha256", "memory_sha256")


def identity():
    protocol = study.digest(HERE/"PROTOCOL.md")
    check(protocol == "f08a0660d23725da36fbda69088c3b575dc596d1d98d748e1a86274b00e31695", "protocol drift")
    for path, digest in INPUTS.values():
        check(study.digest(path/"main.csv") == digest, "source table drift")
    return dict(protocol=protocol, registration="353fcb119021ca59e6747abc0f63d11f096e6d9a",
                inputs={k:v[1] for k,v in INPUTS.items()},
                scripts={p:study.digest(HERE/p) for p in ("instrument.py", "run.py")},
                native_sources={m:sha256(instrument.sources(m)).hexdigest() for m in study.MODES})


def cases():
    previous.verify()
    rows = study.checked_table(previous.DATA/"main.csv", study.assignments())
    entrants = [r for r in rows if r["sensor"]=="intake" and r["arm"]=="delay" and r["active"]]
    focal = tuple(r["seed"] for r in entrants if all(r[k+"_active"] for k in ("normal","novel","flat","novelflat")))
    check(len(entrants)==27 and focal==FOCAL, "wrong matched sample")
    old, = [r for r in a.validate(study.ARCHIVE) if r["seed"]==EARLIER and r["period"]==3
            and r["sensor"]=="intake" and r["arm"]=="delay" and r["active"]]
    return entrants + [old]


def encoded(obj):
    return (json.dumps(obj, sort_keys=True, indent=2)+"\n").encode()


def table(rows, names=HEADER):
    out = StringIO()
    writer = csv.DictWriter(out, fieldnames=names, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode("ascii")


def key(parent, probe):
    alt, flat, cut = probe
    seed = parent["seed"]
    return ("earlier" if seed==EARLIER else "matched", seed, parent["field"] if alt else seed, flat, cut)


def execute(exe, folder, parent):
    seed = parent["seed"]
    path = folder/str(seed)
    path.mkdir()
    line = f"{seed} {parent['field']} 3 3 2\n"
    with (path/"out").open("x") as out, (path/"err").open("x") as err:
        subprocess.run([exe, "frame"], input=line, text=True, cwd=path, stdout=out, stderr=err, check=True)
    values = [int(x) for x in (path/"out").read_text().strip().split(",")]
    check(values[0]==seed, "wrong native seed")
    branches = instrument.BRANCHES
    width = len(a.MEASURES)
    start = len(values) - len(branches)*width
    files = [path/("frame"+s) for s in ("", ".entry", ".0", ".1", ".2", ".3", ".4", ".memory")]
    old = [*study.key(parent), *values[1:start+5*width], *map(study.digest, files)]
    source = dict(zip(a.HEADER, old, strict=True))
    check(source==parent, f"source replay mismatch {seed}")
    rows = {}
    for i, probe in enumerate(branches):
        j = start+i*width
        state = path/f"frame.{i}"
        check(state.stat().st_size>=265472, "short snapshot")
        data = (*key(parent, probe), *values[j:j+width], study.digest(state), study.digest(path/f"frame.{i}.memory"))
        rows[probe] = dict(zip(HEADER, data, strict=True))
    ordered = [rows[p] for p in instrument.GRID]
    native.save(path/"branches.csv", table(ordered))
    return source, ordered


def run(out, jobs):
    check(1<=jobs<=4 and not out.resolve().is_relative_to(study.ROOT), "use 1–4 workers and a fresh private destination")
    out = out.resolve()
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    with (out/".lock").open("xb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        replay(out, jobs)


def replay(out, jobs):
    frozen = identity()
    parents = cases()
    native.save(out/"identity.json", encoded(frozen))
    start = time.monotonic()
    builds = {mode:instrument.build(out, mode) for mode in study.MODES}
    reference = {}
    for mode, exe in builds.items():
        folder = out/("work-"+mode)
        folder.mkdir()
        completed = {}
        with ThreadPoolExecutor(jobs) as pool:
            jobs_by_case = {pool.submit(execute, exe, folder, row):i for i,row in enumerate(parents)}
            try:
                for n, done in enumerate(as_completed(jobs_by_case), 1):
                    i = jobs_by_case[done]
                    completed[i] = done.result()
                    check(not reference or completed[i]==reference[i], f"alternate disagreement {parents[i]['seed']}")
                    print(mode, n, "/", len(parents), round(time.monotonic()-start,1), "s since start", flush=True)
            except BaseException:
                for future in jobs_by_case:
                    future.cancel()
                raise
        check(identity()==frozen, "input changed during replay")
        reference = completed
        ordered = [completed[i] for i in range(len(parents))]
        native.table(out/("source-"+mode+".csv"), [parent for parent,_ in ordered])
        native.save(out/(mode+".csv"), table([r for _,block in ordered for r in block]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--jobs", type=int, choices=range(1,5), default=4)
    args = cli.parse_args()
    run(args.out, args.jobs)
