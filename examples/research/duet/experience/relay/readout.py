"""Replay the surviving blank-extension case and exhaust its terminal sign inputs."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[4]))
from examples.research.duet.experience.seven import study as seven

EXPECTED = "887cf9a4e2a46deba69f9f91fa2966a5be9f45a8ab4b4c8e3fb15e545752ff66"
KEY = 3560424555, 12


def measure(path):
    path.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as work:
        exe = Path(work)/"readout"
        subprocess.run(["g++", "-std=c++20", "-fno-strict-aliasing", "-O3",
                        "-DDUET_UNITS=2", HERE/"readout.cpp", "-o", exe], check=True)
        p = subprocess.run([exe], capture_output=True, check=True)
    (path/"solo.csv").write_bytes((",".join(seven.HEADER)+"\n").encode()+p.stdout)
    (path/"lag.csv").write_bytes(p.stderr)


def summarize(path):
    if sha256((path/"solo.csv").read_bytes()).hexdigest() != EXPECTED:
        raise ValueError("intact replay differs")
    list(seven.decode(path/"solo.csv", [KEY], True))
    seen = set()
    with (path/"lag.csv").open(newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != "uid age width depth lag pairs different favors avoids".split():
            raise ValueError("incorrect readout header")
        rows = []
        for r in reader:
            v = {k: int(x) for k, x in r.items()}
            key = v["uid"], v["lag"]
            if not (key not in seen and 1 <= key[1] <= 12 and v["age"] >= 12
                    and 0 <= v["depth"] <= v["width"] <= 12
                    and min(v["favors"], v["avoids"]) >= 0
                    and v["favors"]+v["avoids"] <= v["different"] <= v["pairs"] == 2048
                    and (not v["different"] or v["depth"] >= v["lag"])):
                raise ValueError("invalid input pair")
            seen.add(key)
            rows.append(v)
    n = len(set(x for x, _ in seen))
    if not (0 < n <= 497 and len(rows) == 12*n):
        raise ValueError("incomplete terminal table")
    for lag in range(1, 13):
        group = [v for v in rows if v["lag"] == lag]
        counts = {k: sum(x[k] for x in group) for k in ("pairs", "different", "favors", "avoids")}
        yield dict(lag=lag, eligible=n, responsive=sum(x["different"] > 0 for x in group), **counts)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if not args.check:
        measure(args.folder)
    data = list(summarize(args.folder))
    writer = csv.DictWriter(sys.stdout, data[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)
