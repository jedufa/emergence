"""Reproduce the two full feedback arms of the completed earned panel."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import subprocess
import tempfile

if __package__:
    from . import ledger
else:
    import ledger


def records(panel):
    with panel.open() as f:
        reader = csv.reader(f)
        header = next(reader)
        if header[:5] != ["seed", "host", "length", "mu", "stage"] or len(header) != 40:
            raise ValueError("unexpected panel schema")
        rows = list(reader)
    if len(rows) != 96*38:
        raise ValueError("incomplete panel")
    cases = []
    for i in range(96):
        key = list(map(str, (1140000019+2113*i, 1150000033+2143*i, 8, 8)))
        block = rows[38*i:38*(i+1)]
        selected = [r for r in block if r[4] in ledger.STAGES]
        if (any(r[:4] != key or len(r) != len(header) for r in block)
                or [r[4] for r in selected] != ledger.STAGES):
            raise ValueError(f"{i} bad identity or checkpoint")
        cases.append((key, selected))
    return cases


def verify(path, expected):
    stages, windows = [], []
    with path.open() as f:
        for line in f:
            if line.startswith("first,"):
                continue
            row = line.rstrip().split(",")
            if row[0] == "window":
                windows.append(row[1:])
            else:
                stages.append(row)
    if stages != expected or len(windows) != 4:
        raise ValueError(f"{path} mismatch with uninstrumented panel")
    for w, stage in zip(windows, stages[6:]):
        prefix = "full_" + w[2] + ("_start" if w[3] == "0" else "")
        if (prefix != stage[4] or w[:2] != stage[:2] or [w[9], w[4], w[5]] != stage[5:8]):
            raise ValueError(f"{path} inconsistent ledger totals")


def replay(panel, root, jobs):
    cases = records(panel)
    root.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=root.resolve()) as tmp:
        exe = ledger.compile_ledger(Path(tmp))

        def one(i):
            key, expected = cases[i]
            name = root/f"origin-{i:02}.csv"
            if not name.exists():
                scratch = Path(tmp)/name.name
                with scratch.open("w") as f:
                    subprocess.run([exe], input=" ".join(key)+"\n", text=True, stdout=f, check=True)
                verify(scratch, expected)
                scratch.replace(name)
            else:
                verify(name, expected)

        with ThreadPoolExecutor(max_workers=jobs) as pool:
            for n, _ in enumerate(pool.map(one, range(len(cases))), 1):
                if n % 8 == 0:
                    print(f"{n} paired origins replayed and checked", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--jobs", type=int, default=2)
    args = p.parse_args()
    replay(args.panel, args.root, args.jobs)
