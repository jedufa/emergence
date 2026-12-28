"""Reproduce the registered six-history blocks with the original delay CPU driver."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[6]
if not __package__:
    sys.path.insert(0, str(ROOT))
from examples.research.duet.experience.duplication.delay import run as native
from tools.assist.research import artifacts

a, check = native.a, native.a.check
ARCHIVE = HERE.parent / "data"
N = 96
SENSORS = ("energy", "intake")
MODES = ("main", "alt")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def assignments():
    for i in range(N):
        for sensor in SENSORS:
            for arm in a.ARMS:
                yield i, 1687100119 + 11801*i, 1697100137 + 11801*i, 3, sensor, arm


def key(row):
    return tuple(row[k] for k in a.IDS)


def alternate(rows):
    chosen = {key(r) for r in rows if r["idx"] == 0}
    for sensor in SENSORS:
        first = next((r for r in rows if r["sensor"] == sensor and r["arm"] == "delay" and r["active"]), None)
        if first is not None:
            chosen.add(key(first))
    return [r for r in rows if key(r) in chosen]


def identity():
    plan = artifacts(json.loads((HERE/"spec.json").read_bytes()))
    ordered = "seed,arm,field,prefix,ticks\n" + "".join(
        f"{s},{sensor}_{arm},{f},57600,14400\n" for _, s, f, _, sensor, arm in assignments())
    check(ordered.encode() == plan["assignments.csv"], "plan order")
    manifest = sha256(plan["manifest.json"]).hexdigest()
    check(manifest == "4a6a5e95cd25315aaa295fc82673c77869b0c00d445b4a8e44282fe4b09817e3", "registration")
    protocol = digest(HERE/"PROTOCOL.md")
    check(protocol == "d444efaec5e7dfe774432aca32e961352acac31f7c4059babc86d8c4632b2712", "protocol")
    return dict(plan=manifest, protocol=protocol, runner=digest(HERE/"study.py"),
                sources={m:digest(ARCHIVE/(m+".sources")) for m in MODES},
                controls={m:digest(ARCHIVE/("controls-"+m+".csv")) for m in MODES})


def checked_table(path, keys):
    rows = a.read(path)
    check([key(r) for r in rows] == list(keys), "incorrect assignment, ordering or coverage")
    for row in rows:
        a.audit_row(row)
    return rows


def case(exe, folder, k):
    case_dir = folder/"-".join(map(str, k))
    case_dir.mkdir(exist_ok=True)
    records = list(case_dir.glob("*.csv"))
    if not records:
        try:
            row = native.execute(exe, k, case_dir)
            path = case_dir/"row.pending"
            native.table(path, [row])
            path.replace(case_dir/(digest(path)+".csv"))
        except BaseException as exc:
            with (case_dir/"attempts.log").open("a") as out:
                print(time.time(), exc, file=out)
            if (case_dir/"failure.txt").exists():
                (case_dir/"failure.txt").rename(case_dir/("failed-"+str(time.time_ns())+".txt"))
            raise
        records = list(case_dir.glob("*.csv"))
    check(len(records) == 1 and records[0].stem == digest(records[0]), "cached receipt drift")
    return checked_table(records[0], [k])[0]


def run(out, jobs):
    out = out.resolve()
    check(not out.is_relative_to(ROOT), "choose a private output directory outside this checkout")
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (out/".lock").open("ab") as lock, tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(jobs) as pool:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        start = time.monotonic()
        frozen = identity()
        native.save(out/"identity.json", (json.dumps(frozen, sort_keys=True, indent=2)+"\n").encode())
        builds = {}
        for mode in MODES:
            exe = native.build.build(Path(work), mode)
            check(native.identity(exe) == (ARCHIVE/(mode+".sources")).read_bytes(), "model drift")
            print(mode, subprocess.check_output([exe], text=True).strip(), flush=True)
            folder = out/("work-"+mode)
            folder.mkdir(exist_ok=True)
            controls = list(pool.map(lambda k: case(exe, folder, k), native.CONTROLS))
            native.verify_controls(controls)
            check(controls == a.read(ARCHIVE/("controls-"+mode+".csv")), "control drift")
            print(mode, "archived controls reproduced", flush=True)
            builds[mode] = exe, folder

        keys = list(assignments())
        reference = None
        for mode, (exe, folder) in builds.items():
            results = {}
            pending = {pool.submit(case, exe, folder, k): k for k in keys}
            try:
                for future in as_completed(pending):
                    results[pending[future]] = future.result()
                    if len(results) % 24 == 0 or len(results) == len(keys):
                        print(mode, len(results), "/", len(keys), round(time.monotonic()-start, 1),
                              "s since start", flush=True)
            except BaseException:
                for future in pending:
                    future.cancel()
                raise
            rows = [results[k] for k in keys]
            check(identity() == frozen, "source changed during run")
            check(reference is None or rows == reference, "alternate disagreement")
            native.table(out/(mode+".csv"), rows)
            reference = alternate(rows)
            keys = [key(r) for r in reference]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--jobs", type=int, choices=range(1, 5), default=4)
    args = cli.parse_args()
    run(args.out, args.jobs)
