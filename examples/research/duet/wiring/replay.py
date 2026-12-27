"""Reproduce the three identified longer.csv cases on one CPU worker."""
import argparse
import csv
from pathlib import Path
import subprocess
import sys
import tempfile

if __package__:
    from .. import longer
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import longer

CASES = ((824002170, 3, -1, 1), (824002170, 4, -1, 1), (824004323, 4, 1, -1))


def cases(panel):
    with panel.open() as f:
        data = csv.reader(f)
        if next(data) != longer.HEADER:
            raise ValueError("unexpected pilot header")
        rows = list(data)
    expected = [(*c, stage) for c in longer.cases() for stage in longer.STAGES]
    if len(rows) != len(expected) or any(row[:8] != list(map(str, k))
                                        for row, k in zip(rows, expected)):
        raise ValueError("incomplete or shuffled pilot")
    kept = [tuple(map(int, row[:7])) for row in rows if row[7] == "intact" and int(row[8])]
    if kept != [(*c, 4, 1, 96) for c in CASES]:
        raise ValueError("unexpected case selection")
    return {c: [[r[1], *r[7:]] for r in rows if tuple(map(int, r[:7])) == (*c, 4, 1, 96)]
            for c in CASES}


def replay(panel, output):
    selected = cases(panel)
    output.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as tmp:
        for c, expected in selected.items():
            seed, n, _, _ = c
            exe = Path(tmp) / f"replay{n}"
            if not exe.exists():
                subprocess.run([*longer.FLAGS, f"-DDUET_UNITS={n}", Path(__file__).with_name("replay.cpp"),
                                "-o", exe], check=True)
            folder = output / f"{seed}-{n}"
            folder.mkdir()
            out = subprocess.check_output([exe], cwd=folder, input=f"{seed}\n", text=True)
            rows = list(csv.reader(out.splitlines()))
            if rows[:9] != expected or len(rows) != 12 + n + n * n:
                raise ValueError("replay mismatch")
            with (folder / "branches.csv").open("x", newline="") as f:
                writer = csv.writer(f, lineterminator="\n")
                writer.writerow(["units", *longer.HEADER[7:]])
                writer.writerows(rows)
            print(seed, n, "all nine stages match", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    replay(args.panel, args.output)
