"""Verify archived transfers, run the timing panel, or score complete origins."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

if __package__:
    from ....delay.paired import summarize
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "delay"))
    from paired import summarize

N = 96
ARCHIVE = "af9877b2f32b63281b5f74529bef246dac6d0f3090f6d1179b2a6d1b6ef8e5ad"
PURE = ("own", "delayed")
STAGES = ("own", "tag_own", "rare_delayed", "delayed", "tag_delayed", "rare_own")
COMMON = ("alive births breeders mutations ticks decisions bad_sites gathers risky_attempts "
          "good bad earned lost prev_neg prev_zero prev_pos after_neg after_zero after_pos").split()
MARKED = ("copies carriers founder_credits credits transmitted marked_decisions marked_good "
          "marked_bad marked_earned marked_lost").split()
HEADER = ["seed", "host", "stage", *COMMON, *MARKED]


def validate(i, rows, replay=False):
    stages = PURE if replay else STAGES
    host = 1080000021 + 2143*i if replay else 1130000009 + 2153*i
    if len(rows) != len(stages):
        raise ValueError(f"incomplete origin {i}")
    for j, (row, stage) in enumerate(zip(rows, stages)):
        if (len(row) != len(HEADER) or row[:3] != [str(1070000009 + 2113*i), str(host), stage]
                or not all(v.isascii() and v.isdecimal() for v in row[3:])):
            raise ValueError(f"invalid identity or layout {i} {stage}")
        x = dict(zip(HEADER[3:], map(int, row[3:])))
        if (not 1 <= x["ticks"] <= 3600 or (x["alive"] and x["ticks"] != 3600)
                or x["alive"] > 512 or x["mutations"] or x["breeders"] > x["births"]
                or not 2*x["births"] <= x["decisions"] <= 512*x["ticks"]
                or not x["bad"] <= x["risky_attempts"] <= min(x["bad_sites"], x["gathers"])
                or x["good"] > x["gathers"] - x["risky_attempts"]
                or x["bad_sites"] > x["decisions"]
                or x["decisions"] != sum(x["prev_"+s] for s in ("neg", "zero", "pos"))
                or x["gathers"] != sum(x["after_"+s] for s in ("neg", "zero", "pos"))
                or any(x["after_"+s] > x["prev_"+s] for s in ("neg", "zero", "pos"))):
            raise ValueError(f"invalid population or action counts {i} {stage}")
        for p in ("", "marked_"):
            if (not x[p+"good"] <= x[p+"earned"] <= 7*x[p+"good"] or
                    not x[p+"bad"] <= x[p+"lost"] <= 7*x[p+"bad"]):
                raise ValueError(f"invalid harvest {i} {stage}")
        if (x["carriers"] > x["alive"] or not x["carriers"] <= x["copies"] <= 2*x["carriers"]
                or x["copies"] > x["transmitted"]
                or not x["founder_credits"] <= x["transmitted"] <= x["credits"] <= 2*x["births"]
                or x["credits"] > x["marked_decisions"]
                or x["marked_good"] + x["marked_bad"] > x["marked_decisions"]
                or any(x["marked_"+k] > x[k] for k in ("decisions","good","bad","earned","lost"))
                or (stage in PURE and any(x[k] for k in MARKED))
                or (stage not in PURE and x["marked_decisions"] < 16)):
            raise ValueError(f"invalid tag accounting {i} {stage}")
        if stage.startswith("tag_") and row[3:3+len(COMMON)] != rows[j-1][3:3+len(COMMON)]:
            raise ValueError(f"neutral marker changed the pure population {i} {stage}")
    return rows


def archive(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != ARCHIVE:
        raise ValueError("unexpected personal.csv digest")
    rows = csv.DictReader(raw.decode("ascii").splitlines())
    expected = [[r[k] for k in HEADER[:3+len(COMMON)]] for r in rows if r["stage"] in PURE]
    if len(expected) != N*2:
        raise ValueError("incomplete archived transfers")
    return expected


def run(output, jobs, personal=None):
    replay = personal is not None
    expected = archive(personal) if replay else None
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        exe = Path(tmp).resolve() / "timing"
        subprocess.run(["g++", "-std=c++20", "-O3", "-fno-strict-aliasing",
                        Path(__file__).with_suffix(".cpp"), "-o", exe], check=True)

        def one(i):
            data = subprocess.check_output([exe, "--replay" if replay else "--fresh"],
                                           input=f"{i}\n", text=True)
            rows = validate(i, list(csv.reader(data.splitlines())), replay)
            if replay and [r[:3+len(COMMON)] for r in rows] != expected[2*i:2*i+2]:
                raise ValueError(f"archived replay mismatch at origin {i}")
            return rows

        with output.open("x", newline="") as f, ThreadPoolExecutor(jobs) as pool:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(HEADER)
            for block in pool.map(one, range(N)):
                writer.writerows(block)
                f.flush()


def load(path):
    with path.open() as f:
        reader = csv.reader(f)
        if next(reader, None) != HEADER:
            raise ValueError("unexpected header")
        rows = list(reader)
    m = len(STAGES)
    if len(rows) != N*m:
        raise ValueError("expected 96 complete origins")
    for i in range(N):
        validate(i, rows[i*m:(i+1)*m])
    data = {}
    for j, stage in enumerate(STAGES):
        x = {name: np.array([int(r[h]) for r in rows[j::m]]) for h, name in enumerate(HEADER[3:], 3)}
        x["net"] = x["earned"] - x["lost"]
        x["survival"] = (x["alive"] > 0).astype(int)
        x["retained"] = (x["copies"] > 0).astype(int)
        x["frequency"] = x["copies"] / (2*np.maximum(x["alive"], 1))
        x["marked_net"] = x["marked_earned"] - x["marked_lost"]
        data[stage] = x
    return data


def effects(d):
    result = {"pure_delayed_"+k: d["delayed"][k] - d["own"][k] for k in ("breeders", "net")}
    for active, neutral in (("rare_delayed", "tag_own"), ("rare_own", "tag_delayed")):
        result[active+"_above_initial"] = d[active]["frequency"] - 1/16
        for k in ("frequency", "copies", "founder_credits"):
            result[active+"_"+k] = d[active][k] - d[neutral][k]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("replay", "run", "score", "arms"))
    parser.add_argument("csv", type=Path, help="new file for replay/run, existing panel for score/arms")
    parser.add_argument("--personal", type=Path, help="original personal.csv for replay only")
    parser.add_argument("--jobs", type=int, default=3, choices=(1, 2, 3))
    args = parser.parse_args()
    if (args.mode == "replay") != (args.personal is not None):
        parser.error("--personal is required for replay and only valid for replay")
    if args.mode in ("run", "replay"):
        run(args.csv, args.jobs, args.personal)
        return
    data = load(args.csv)
    if args.mode == "score":
        results = summarize(effects(data), seed=1135007, draws=20000)
    else:
        results = [dict(stage=arm, n=N, **{k: float(v.mean()) for k, v in x.items()})
                   for arm, x in data.items()]
    writer = csv.DictWriter(sys.stdout, list(results[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(results)


if __name__ == "__main__":
    main()
