"""Optional engineering replay. Never extends the registered sample or modifies its tables."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import subprocess
import sys
import tempfile

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[7]))
from examples.research.duet.experience.duplication.delay.matched import audit, study

native, check = study.native, study.check


def crosscheck(out, jobs):
    out = out.resolve()
    check(not out.is_relative_to(study.ROOT), "use a new private directory")
    check(1 <= jobs <= 4, "choose one to four workers")
    summary = audit.verify()
    rows = study.checked_table(audit.DATA/"main.csv", study.assignments())
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    source = study.digest(Path(__file__))
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(jobs) as pool:
        exe = native.build.build(Path(work), "alt")
        check(native.identity(exe) == (study.ARCHIVE/"alt.sources").read_bytes(), "model drift")
        print(subprocess.check_output([exe], text=True).strip(), flush=True)
        controls = list(pool.map(lambda key: study.case(exe, out, key), native.CONTROLS))
        native.verify_controls(controls)
        check(controls == study.a.read(study.ARCHIVE/"controls-alt.csv"), "control drift")
        jobs_by_row = {pool.submit(study.case, exe, out, study.key(row)): i for i, row in enumerate(rows)}
        replay = [None] * len(rows)
        try:
            for n, finished in enumerate(as_completed(jobs_by_row), 1):
                i = jobs_by_row[finished]
                replay[i] = finished.result()
                check(replay[i] == rows[i], f"alternate disagreement on {study.key(rows[i])}")
                if n % 48 == 0:
                    print(n, "/", len(rows), flush=True)
        except BaseException:
            for job in jobs_by_row:
                job.cancel()
            raise
    native.table(out/"all-alt.csv", replay)
    digest = study.digest(out/"all-alt.csv")
    check(digest == summary["sha256"]["main.csv"], "full alternate table differs")
    check(audit.verify() == summary and source == study.digest(Path(__file__)), "replay inputs changed")
    result = dict(registered_replays=summary["alternate_rows"], engineering_replays=len(replay),
                  runner_sha256=source, table_sha256=digest, ok=True)
    native.save(out/"receipt.json", (json.dumps(result, sort_keys=True)+"\n").encode())
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--jobs", type=int, choices=range(1, 5), default=4)
    args = cli.parse_args()
    print(json.dumps(crosscheck(args.out, args.jobs), sort_keys=True))
