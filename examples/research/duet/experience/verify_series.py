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
           ("empty", "empty", "empty-effects"), ("sparse", "full", "effects"),
           ("bias", "bias", "effects"), ("seven", "seven", "effects")]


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
        invoke("reversal/audit.py", tmp, "--calendar")
        invoke("reversal/describe.py", tmp)
        for file in tmp.glob("*.csv"):
            if not file.stem.isdigit():
                require((path/file.name).read_bytes() == file.read_bytes(), "different "+file.name)


def add_followups(root, result):
    from examples.research.duet.experience import from_zero
    from examples.research.duet.experience.timing import replay as long_run
    from examples.research.duet.experience.bias import study as b

    raw = root/"bias/bias.csv"
    selected = root/"bias/selected.csv"
    from_zero.verify(selected)
    require((root/"bias/ledger.csv").read_bytes() == (HERE/"bias/ledger.csv").read_bytes(),
            "founder ledger differs")
    with raw.open(newline="") as f:
        matching = [r for r in csv.DictReader(f) if r["seed"] == str(from_zero.SEED)
                    and r["constant"] == "1" and r["phase"] != "short"]
    same(matching, records(selected), b.HEADER, "native-row example differs")
    require((root/"roots/counters.csv").read_bytes() == selected.read_bytes(),
            "family trace differs")
    with tempfile.TemporaryDirectory() as work:
        tmp = Path(work)/"trace"
        shutil.copytree(root/"roots", tmp)
        invoke("roots/trace.py", tmp, "--check", "--archive", raw.resolve())
        for file in tmp.glob("*"):
            require(file.read_bytes() == (root/"roots"/file.name).read_bytes(),
                    "different family trace "+file.name)
    invoke("inherited/score.py", root/"inherited", "--check", "--bias", raw)
    for name in ("inherited/births", "inherited/windows", "bias/selected", "bias/ledger",
                 "roots/lives", "roots/terminal", "roots/link"):
        result[name] = stats(root/(name+".csv"))
    for folder, table, prior in [("ceiling", "ceiling", root/"growth/fresh.csv"),
                                  ("timing", "timing", raw)]:
        path = root/folder/(table+".csv")
        effects = root/folder/"effects.csv"
        calculated = invoke(folder+"/study.py", path, "--check", "--against", prior)
        require(calculated == effects.read_bytes(), "different effects for "+folder)
        result[folder] = dict(raw=stats(path), effects=stats(effects))
    with (HERE/"growth/contrasts.csv").open(newline="") as a, (root/"growth/fresh-effects.csv").open(newline="") as bfile:
        require(list(csv.reader(a)) == list(csv.reader(bfile)), "different published growth contrasts")
    groups = {}
    for r in records(root/"timing/timing.csv"):
        if int(r["part"]) < 22:
            continue
        key = r["seed"], r["constant"], r["phase"]
        fields = groups.setdefault(key, dict.fromkeys(["probes", "different", "favors", "avoids"], 0))
        for name in fields:
            fields[name] += int(r[name])
    for r in records(HERE/"timing/responses.csv"):
        v = groups.pop((r["seed"], r["constant"], r["phase"]))
        signed = (v["favors"]-v["avoids"])/max(1, v["probes"])
        require(all(int(r[name]) == v[name] for name in v) and abs(float(r["response"])-signed) < 1e-9,
                "different timing response")
    require(not groups, "missing response")
    for ix in long_run.HASH:
        path = root/f"timing/solo{ix}.csv"
        long_run.verify(path, ix)
        key = long_run.study.KEYS[ix]
        actual = [r for r in records(root/"timing/timing.csv") if int(r["seed"]) == key[0]
                  and r["phase"] in ("source", "switch", "switch_parity")]
        same(actual, records(path), long_run.study.HEADER, "different extended replay")
        result["timing/solo"+str(ix)] = stats(path)


    # Recompute the birth intervention and the post-pilot relay replication.
    changed = root/"edge63"
    expected = invoke("edge63/study.py", changed, "--read", "--bias", raw)
    require(expected == (changed/"summary.csv").read_bytes(), "different birth intervention")
    invoke("relay/score.py", root/"relay", root/"seven/seven.csv", "--check")
    invoke("relay/replicate.py", root/"paired", "--check")
    chosen = root/"readout"
    require(invoke("relay/readout.py", chosen, "--check") == (chosen/"summary.csv").read_bytes(),
            "different terminal probes")
    trial = [r for r in records(root/"paired/blank.csv") if r["seed"] == "3560424555"
             and r["phase"] in ("source", "hard")]
    same(trial, records(chosen/"solo.csv"), list(trial[0]), "different seven-sign replay")
    for folder, files in [("readout", ("solo", "lag", "summary")), ("edge63", ("panel", "summary", "divergence")),
                          ("relay", ("relay", "origins", "comparisons")),
                          ("paired", ("relay", "blank", "origins", "effects"))]:
        result[folder] = {k: stats(root/folder/(k+".csv")) for k in files}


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
    add_followups(root, result)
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
