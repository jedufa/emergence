"""Rest-only W32 energy accounting. No CUDA, archived results or third-party packages."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from itertools import product
from pathlib import Path
import subprocess
import tempfile


N = 64
STOPS = (200, 512, 1024, 1800, 3600)
CONDITIONS = tuple(product(("native", "60"), (30, 31, 60, 61, 100), (80, 60)))
HEADER = ("seed founders minimum credit checkpoint ticks alive zero_alive initial energy lost "
          "child_credits parent_fees injection rests uptake births founder_payments breeders twice "
          "late_births late_breeders window_births window_breeders depth deaths exhausted aged "
          "health_loss reused reused_zero reuse_loss").split()
CUMULATIVE = HEADER[10:22] + HEADER[24:]


def seed(i):
    return 950000017 + 2111 * i


def compile_ledger(exe):
    subprocess.run(["g++", "-std=c++20", "-O3", "-fno-strict-aliasing",
                    Path(__file__).with_name("ledger.cpp"), "-o", exe], check=True)


def validate(case, rows):
    """Check energy, parent payments and event counts without rereading engine state."""
    _, start, threshold, credit = case
    if len(rows) != len(STOPS):
        raise ValueError("incomplete checkpoints")
    prior = dict.fromkeys(HEADER, 0)
    prior["alive"] = 256
    births_at_1024 = 0
    for stop, row in zip(STOPS, rows):
        if (len(row) != len(HEADER) or row[:5] != list(map(str, (*case, stop)))
                or not all(v.isascii() and v.isdigit() for v in row[5:])):
            raise ValueError("bad identity or schema")
        r = dict(zip(HEADER[5:], map(int, row[5:])))
        alive, births, deaths = r["alive"], r["births"], r["deaths"]
        if (r["initial"] != (45203 if start == "native" else 15360)
                or r["child_credits"] != credit * births or r["parent_fees"] != 60 * births
                or r["injection"] != r["child_credits"] - r["parent_fees"]
                or r["energy"] + r["lost"] != r["initial"] + r["injection"]
                or not alive-r["zero_alive"] <= r["energy"] <= 300*(alive-r["zero_alive"])
                or r["uptake"]):
            raise ValueError("energy balance failed")
        if (alive != 256 + births - deaths or alive > 512
                or r["aged"] + r["health_loss"] + r["exhausted"] != deaths
                or r["reused"] > min(births, deaths) or r["reuse_loss"] > r["lost"]
                or r["reused_zero"] > min(r["reused"], r["exhausted"])
                or not 1 <= r["ticks"] <= stop or (alive and r["ticks"] != stop)
                or not 2*births <= r["rests"] <= 512*r["ticks"]
                or r["depth"] > min(births, r["ticks"])
                or (threshold > 30 and (r["zero_alive"] or r["exhausted"]))):
            raise ValueError("lifecycle accounting failed")
        if stop == 1024:
            births_at_1024 = births
        if (r["founder_payments"] + r["breeders"] + r["twice"] != 2 * births
                or not r["twice"] <= r["breeders"] <= births
                or r["window_births"] != births - prior["births"]
                or r["window_breeders"] > min(r["window_births"], r["breeders"]-prior["breeders"])
                or r["late_births"] != (births - births_at_1024 if stop > 1024 else 0)
                or r["late_breeders"] > min(r["late_births"], r["breeders"])
                or (threshold > credit-30 and r["twice"])
                or (threshold > credit and r["breeders"])
                or (start == "60" and threshold > 60 and births)):
            raise ValueError("birth or parent accounting failed")
        if (r["ticks"] < prior["ticks"] or any(r[k] < prior[k] for k in CUMULATIVE)
                or (not prior["alive"] and any(r[k] != prior[k] for k in ["ticks", *CUMULATIVE]))):
            raise ValueError("invalid cumulative history")
        prior = r
    return rows


def one(exe, i):
    cases = [(seed(i), *condition) for condition in CONDITIONS]
    text = "".join(" ".join(map(str, case)) + "\n" for case in cases)
    output = subprocess.check_output([exe], input=text, text=True)
    rows = list(csv.reader(output.splitlines()))
    if len(rows) != len(STOPS) * len(cases):
        raise ValueError("missing or extra conditions")
    for j, case in enumerate(cases):
        validate(case, rows[j*len(STOPS):(j+1)*len(STOPS)])
    return rows


def run(output, jobs):
    output.mkdir(exist_ok=False, parents=True)
    partial = output / "ledger.part"
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "ledger"
        compile_ledger(exe)
        with partial.open("x", newline="") as f, ThreadPoolExecutor(jobs) as pool:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(HEADER)
            for i, rows in enumerate(pool.map(lambda j: one(exe, j), range(N)), 1):
                writer.writerows(rows)
                f.flush()
                if i % 8 == 0:
                    print(f"{i}/{N} paired seeds", flush=True)
    partial.rename(output / "ledger.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path, help="new directory for ledger.csv")
    p.add_argument("--jobs", type=int, default=2, choices=[1, 2])
    args = p.parse_args()
    run(args.output, args.jobs)
