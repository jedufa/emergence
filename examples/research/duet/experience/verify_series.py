"""Recheck the growing-memory evidence bundle without launching new worlds."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
if not __package__:
    sys.path.insert(0, str(HERE.parents[3]))
from examples.research.duet.experience import one_world
from examples.research.duet.experience.unforced import study as u

# Folder, measurements basename, contrasts basename
STUDIES = [("growth", "fresh", "fresh-effects"), ("launch", "launch", "launch-effects"),
           ("unforced", "panel", "panel-effects"), ("horizon", "horizon", "horizon-effects"),
           ("empty", "empty", "empty-effects"), ("sparse", "full", "effects")]


def require(condition, label):
    if not condition:
        raise ValueError(label)


def records(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def stats(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        n = 0
        for line in stream:
            h.update(line)
            n += 1
    return dict(records=n-1, sha256=h.hexdigest())


def invoke(name, *args):
    return subprocess.check_output([sys.executable, "-B", HERE/name, *args])


def same(rows1, rows2, fields, label):
    def projection(rows):
        return [tuple(row[k] for k in fields) for row in rows]
    require(rows1 and projection(rows1) == projection(rows2), label)


def discovery(root):
    one_world.verify(root/"unforced/discovery.csv")
    original = records(root/"launch/launch.csv")
    test = root/"unforced/diagnosis.csv"
    # Exhaust the iterator to check the EOF sentinel.
    list(u.decode(test, [u.CASE]))
    rows = records(test)
    raw = [v for v in rows if v["arm"] == "free" and v["phase"] in ("source", "hard")]
    same(raw, records(root/"unforced/discovery.csv"), u.HEADER, "branch changed discovery")
    trace = records(root/"horizon/horizon.csv")
    overlap = ("ticks decisions good bad earned lost gathers risk births breeders active wide deep "
               "silent links copied power silent_power largest oldest additions deletions "
               "point_changes up_attempts down_attempts max_birth").split()
    for arm, policy in [("free", "1"), ("bare", "0")]:
        prior = [r for r in original if r["seed"] == str(u.CASE) and r["policy"] == policy
                 and r["low"] == r["scattered"] == "0"]
        check = [v for v in rows if v["arm"] == arm and v["phase"] in ("source", "hard")]
        same(prior, check, overlap + u.HEADER[5:11], "different launch history "+arm)
    for mode, keep, phase in [("source", "6", "source"), ("repeat", "6", "hard"), ("repeat", "1", "short")]:
        subset = [v for v in trace if v["weather"] == str(u.CASE)
                  and v["mode"] == mode and v["keep"] == keep]
        check = [v for v in rows if v["arm"] == "free" and v["phase"] == phase]
        same(subset, check, ["start"]+u.OUTPUT.split(), "different horizon "+phase)

    reconstructed = records(root/"spark/original.csv")
    require(len(reconstructed) == 4, "expected four early family rows")
    for v in reconstructed:
        require(v in original, "early family does not match launch table")


def inherited(root):
    w = json.loads((HERE/"lineage/witness.json").read_text())
    for name in ("counters", "paths"):
        expected = w[name+"_sha256"]
        require(stats(root/f"lineage/{name}.csv")["sha256"] == expected, "different "+name)
    rows = records(root/"growth/fresh.csv")
    selected = [r for r in rows if r["seed"] == str(w["decision"]["seed"])
                and r["arm"] == "grow" and r["task"] == "alternating"
                and r["phase"] in ("source", "hard")]
    observations = records(root/"lineage/counters.csv")
    same(selected, observations, list(selected[0]), "decision trace differs from growth panel")


def reversal(root):
    # The original read command writes summaries. Use a disposable directory.
    path = root/"reversal"
    with tempfile.TemporaryDirectory() as work:
        tmp = Path(work)
        for i in range(80):
            name = f"{i:03}.csv"
            shutil.copyfile(path/name, tmp/name)
        invoke("reversal/study.py", tmp, "--read")
        invoke("reversal/audit.py", tmp)
        invoke("reversal/describe.py", tmp)
        for file in tmp.glob("*.csv"):
            if not file.stem.isdigit():
                require((path/file.name).read_bytes() == file.read_bytes(), "different "+file.name)


def verify(root):
    result = {}
    for folder, table, contrasts in STUDIES:
        raw = root/folder/(table+".csv")
        effects = root/folder/(contrasts+".csv")
        calculated = invoke(folder+"/study.py", raw, "--check")
        require(calculated == effects.read_bytes(), "different effects for "+folder)
        result[folder] = dict(raw=stats(raw), effects=stats(effects))
    invoke("chronicle/audit.py", root/"chronicle/unbroken.csv", root/"chronicle", "--check")
    result["chronicle"] = stats(root/"chronicle/windows.csv")
    discovery(root)
    inherited(root)
    reversal(root)
    result["reversal"] = {name: stats(root/f"reversal/{name}.csv")
                          for name in ("windows", "chromosomes", "effects")}
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("--against", type=Path, help="optionally compare with the committed fingerprints")
    args = cli.parse_args()
    measured = verify(args.data)
    if args.against:
        require(measured == json.loads(args.against.read_text()), "published fingerprints differ")
    print(json.dumps(measured, indent=2, sort_keys=True))
