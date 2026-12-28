"""Recompute the two flags and independently replay one fixed-priority entrant."""
from pathlib import Path
import argparse
import csv
from hashlib import sha256
import json
import subprocess
import sys
import tempfile
import zlib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parents[3]))
from examples.research.duet.experience.origin_link.forecast import prediction

DRIVER = ROOT / "baseline/native/examples/research/duet/experience/filters/vote.cpp"
COLUMNS = json.loads((ROOT / "baseline/columns.json").read_bytes())


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return sha256(data).hexdigest()


def read(folder, seed):
    return zlib.decompress((folder / "data" / f"{seed}.z").read_bytes())


def behavior(windows):
    net = sum(int(x["favors"]) - int(x["avoids"]) for x in windows[-3:])
    probes = sum(int(x["probes"]) for x in windows[-3:])
    return net, probes, int(probes > 0 and 4 * net >= probes)


def replay(folder, row):
    seed = int(row["seed"])
    record = json.loads(read(folder, seed))
    start = record["start"]
    with tempfile.TemporaryDirectory() as work:
        exe = Path(work) / "vote"
        source = Path(work) / "source"
        prefix = Path(work) / "prefix"
        subprocess.run(["g++", "-O2", "-std=c++20", "-fno-strict-aliasing", "-DDUET_UNITS=2",
                        str(DRIVER), "-o", str(exe)], check=True)
        run = subprocess.run([exe, prefix, source], input=f"{seed}\n{seed} 0\n{seed} 8\n",
                             capture_output=True, text=True, check=True)
        lines = run.stdout.splitlines()
        check(len(lines) == 33 and lines[24] == "READY", "incomplete native trace")
        raw = source.read_bytes()
        check(digest(raw) == row["source"] == start["source_sha256"], "boundary changed")
        check(digest(prefix.read_bytes()) == row["prefix"] == start["prefix"], "prefix changed")

    def decode(line):
        fields = next(csv.reader([line]))
        fields[9:9] = [row["source"], row["prefix"]]
        return dict(zip(COLUMNS, fields, strict=True))

    windows = list(map(decode, lines[:24]))
    check([{k: r[k] for k in COLUMNS[10:]} for r in windows] == start["development"],
          "development changed")
    for j in range(2):
        check(list(map(decode, lines[25+4*j:29+4*j])) == record["branches"][j]["rows"],
              f"challenge {j} changed")
    last = {key: int(windows[-1][key]) for key in ["active", "power", "deep"]}
    calls = prediction(raw, last)
    for k, label in [("prior", "prior"), ("curve", "curvature"), ("gap", "two_step"),
                     ("carriers", "carriers"), ("forecast", "pattern_flag")]:
        check(int(row[k]) == calls[label], f"impulse census changed at {k}")
    check(behavior(windows)[2] == int(row["behavioral"]), "replayed response flag changed")
    print("Selected replay", seed, "native stdout SHA-256", digest(run.stdout.encode()))
    print("Entry", last, "impulse census", calls, "net, probes, flag", behavior(windows))


def evaluate(folder):
    with (folder / "origins.csv").open(newline="") as src:
        rows = list(csv.DictReader(src))
    check([int(r["seed"]) for r in rows] == [2251000001 + i * 15013 for i in range(96200, 96264)],
          "wrong assignment")
    entrants, errors, survivors = [], [], []
    for row in rows:
        raw = read(folder, int(row["seed"]))
        check(digest(raw) == row["sha256"], "record checksum mismatch")
        data = json.loads(raw)
        census = data["start"]["census"]
        n = census["living"]
        check(n == int(row["living"]), "entry mismatch")
        if not n:
            check(not data["branches"] and all(not row[k] for k in
                                               ["forecast", "behavioral", "end", "restricted"]),
                  "spurious result")
            continue
        entrants.append(row)
        check([int(r["rows"][-1]["active"]) for r in data["branches"]]
              == [int(row[k]) for k in ("end", "restricted")], "outcome mismatch")
        structure = int(census["carriers"] * 3 >= n)
        net, probes, response = behavior(data["start"]["development"])
        check([structure, net, probes, response] ==
              [int(row[k]) for k in ("forecast", "response_n", "response_d", "behavioral")],
              "forecast mismatch")
        alive = int(row["end"]) > 0
        if alive:
            survivors.append(row)
        if structure != alive or response != alive:
            errors.append(row)
    for k in ("forecast", "behavioral"):
        print(k, "TP FP FN TN", [sum((int(r[k]), int(r["end"]) > 0) == pair for r in entrants)
                                  for pair in [(1, True), (1, False), (0, True), (0, False)]])
    print("Errors in either flag", [r["seed"] for r in errors])
    if entrants:
        replay(folder, (errors or survivors or entrants)[0])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("survey", type=Path)
    evaluate(cli.parse_args().survey)
