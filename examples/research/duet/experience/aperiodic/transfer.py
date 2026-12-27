"""Reproduce the selected bidirectional transfer. No earlier file is needed."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[4]))
from examples.research.duet.experience.aperiodic import cross

SEED = 3810240179
HEADER = [*cross.HEADER[:2], "treatment", "shuffle", *cross.HEADER[2:]]
TREATMENTS = (("self", 0), *[(t, i) for t in ("within", "across") for i in range(4)])
REFERENCE = {
    "one": "0998d13a3a084dc6bf94397233c9a04d5d2778b31c66b076eef39831c7cb5686",
    "two": "680dececbd0a7ff90cb9a1e2823b72aadb2f561f777625a326b405f8e671af9a",
}


def schedule():
    yield from (("base", 0, "source", i) for i in range(1, 25))
    for mode, trial in TREATMENTS:
        for phase in cross.ORDER:
            yield from ((mode, trial, phase, i) for i in range(1, 5))


def validate(recipient, rows):
    stages = list(schedule())
    if len(rows) != len(stages):
        raise ValueError("incomplete recipient")
    for row, key in zip(rows, stages):
        if len(row) != len(HEADER) or row[:6] != list(map(str, (SEED, recipient, *key))):
            raise ValueError("wrong identity or order")
    source = [[*r[:2], *r[4:]] for r in rows[:24]]
    summary = []
    for mode, trial in TREATMENTS:
        group = [r for r in rows if r[2:4] == [mode, str(trial)]]
        a, b = [r[6:10] for r in group if r[5] == "1"]
        n, older, newer, both = map(int, a)
        if (a != b or a[0] != source[-1][4] or n <= 0 or min(older, newer, both) < 0
                or older+newer+both > n or mode == "self" and a != source[-1][4:8]):
            raise ValueError("invalid transfer probe")
        if any(any(map(int, r[6:10])) for r in group if r[5] != "1"):
            raise ValueError("probe after intervention boundary")
        # Strip the extra immediate probes before checking the ordinary
        # records. Self must reproduce all 32 earlier measurements.
        panel = source + [[*r[:2], *r[4:6], *(["0"]*4), *r[10:]] for r in group]
        data = cross.validate((SEED, recipient), panel)
        if mode == "self":
            content = "".join(",".join(row)+"\n" for row in panel).encode()
            if sha256(content).hexdigest() != REFERENCE[recipient]:
                raise ValueError("restoration differs from the original history")
        result = dict(recipient=recipient, treatment=mode, shuffle=trial, eligible=n,
                      older=older, newer=newer, both=both, preference=(older-newer)/n)
        for phase in cross.ORDER:
            result[phase+"_alive"] = data[phase, 4]["active"]
            result[phase+"_ticks"] = sum(data[phase, i]["ticks"] for i in range(1, 5))
        summary.append(result)
    return summary


def run(path, jobs):
    with tempfile.TemporaryDirectory() as work, path.open("x", newline="") as stream:
        exe = Path(work)/"transfer"
        subprocess.run(["g++", "-std=c++20", "-fno-strict-aliasing", "-O3",
                        "-DDUET_UNITS=2", HERE/"transfer.cpp", "-o", exe], check=True)

        def one(name):
            text = subprocess.check_output([exe], input=name+"\n", text=True)
            rows = list(csv.reader(text.splitlines()))
            validate(name, rows)
            return rows

        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(HEADER)
        with ThreadPoolExecutor(jobs) as pool:
            for rows in pool.map(one, cross.ORDER):
                writer.writerows(rows)
                stream.flush()


def summarize(path):
    with path.open(newline="") as stream:
        reader = csv.reader(stream)
        if next(reader, None) != HEADER:
            raise ValueError("incorrect header")
        for arm in cross.ORDER:
            yield from validate(arm, [next(reader, []) for _ in schedule()])
        if next(reader, None) is not None:
            raise ValueError("trailing data")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--jobs", type=int, default=2, choices=(1, 2))
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if not args.check:
        run(args.output, args.jobs)
    records = list(summarize(args.output))
    writer = csv.DictWriter(sys.stdout, fieldnames=records[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
