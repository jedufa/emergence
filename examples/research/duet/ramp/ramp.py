"""Equal-duration hazard schedules on the first 12 transport recovery cases."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from itertools import islice
from pathlib import Path
import subprocess
import sys
import tempfile

if __package__:
    from .. import recovery
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import recovery

N = 12
ARMS = ("transport both_smooth both_coarse both_early a_leads a_later_b a_gate b_leads "
        "a_dip both_hold a_skew alternate").split()
STAGES = recovery.TRAIN + ["flux_start", "flux"]
END = [3600, 6000, 9000, 12000, 14400, 1800, 7200]
HEADER = recovery.HEADER + ["elapsed", "minimum"]


def reference(path):
    records = []
    with path.open() as f:
        reader = csv.reader(f)
        if next(reader) != recovery.HEADER:
            raise ValueError("unexpected recovery header")
        for i in range(N):
            block = list(islice(reader, len(recovery.ORDER)))
            recovery.validate(recovery.seeds(i), block)
            records.append([r for r in block if r[4] == "transport" and r[5] in STAGES])
    return records


def run(root, jobs):
    root.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        exe = Path(tmp).resolve() / "ramp"
        subprocess.run(recovery.panel.FLAGS + [Path(__file__).with_suffix(".cpp"), "-o", exe],
                       check=True)

        def one(i):
            data = " ".join(map(str, recovery.seeds(i))) + "\n"
            output = subprocess.check_output([exe], input=data, text=True)
            with (root / f"run-{i:02}.csv").open("x") as f:
                f.write(output)

        with ThreadPoolExecutor(jobs) as pool:
            list(pool.map(one, range(N)))


def check(root, records):
    result = []
    for i, controls in enumerate(records):
        with (root / f"run-{i:02}.csv").open() as f:
            rows = list(csv.reader(f))
        if len(rows) != len(ARMS)*len(STAGES) or [r[:-2] for r in rows[:len(STAGES)]] != controls:
            raise ValueError(f"{i} missing data or failed replay")
        for arm in ARMS:
            for stage, end in zip(STAGES, END):
                row = rows.pop(0)
                if (len(row) != len(HEADER) or row[:6] != list(
                        map(str, (*recovery.seeds(i), arm, stage)))):
                    raise ValueError(f"{i} unexpected configuration")
                r = {k: v if k in ("path", "stage") else int(v) for k, v in zip(HEADER, row)}
                if stage in ("warm", "flux_start"):
                    tick, alive = 0, 256
                elapsed = r["elapsed"] - tick
                if (not 0 <= r["minimum"] <= min(alive, r["alive"]) <= 512
                        or r["alive"] > 512 or r["elapsed"] > end
                        or (r["alive"] and r["elapsed"] != end)
                        or (not alive and (elapsed or r["alive"]))
                        or not elapsed <= r["decisions"] <= 512*elapsed
                        or r["decisions"] != sum(r[k] for k in ("gg", "gb", "bg", "bb"))
                        or (stage not in recovery.TRAIN and r["mutations"])
                        or not 0 <= r["breeders"] <= r["births"] <= r["decisions"]//2):
                    raise ValueError(f"{i} {arm} {stage} invalid checkpoint")
                tick, alive = r["elapsed"], r["alive"]
                result.append(r)
    return result


def summarize(rows, arm):
    def select(path, stage):
        return [r for r in rows if r["path"] == path and r["stage"] == stage]
    counts = {stage: sum(r["alive"] > 0 for r in select(arm, stage)) for stage in STAGES}
    late, base = select(arm, "flux"), select("transport", "flux")
    wins = sum(r["alive"] > 0 and b["alive"] == 0 for r, b in zip(late, base))
    losses = sum(b["alive"] > 0 and r["alive"] == 0 for r, b in zip(late, base))
    return dict(path=arm, n=N, **counts, wins=wins, losses=losses,
                training_ticks=sum(r["elapsed"] for r in select(arm, "hard"))/N,
                breeders=sum(r["breeders"] for r in late)/N,
                breeding_survivors=sum(r["alive"] > 0 and r["breeders"] > 0 for r in late))


def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("recovery", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--score-only", action="store_true")
    args = p.parse_args()
    control = reference(args.recovery)
    if not args.score_only:
        run(args.root, args.jobs)
    rows = check(args.root, control)
    write(args.root / "observations.csv", rows)
    write(args.root / "summary.csv", [summarize(rows, arm) for arm in ARMS])
    print(f"Matched {N*len(STAGES)} full recovery checkpoints.")
