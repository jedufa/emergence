"""Reproduce the four-regime continuation and validate matching historical windows."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
if __package__:
    from .. import moderate
else:
    sys.path.insert(0, str(HERE.parent))
    import moderate

ARCHIVE = "f96fbb0286d60726c8e34e6304500ad8c49dd0eabe5760cb0e9b0f468e076b8a"
ARMS = ("neither", "native", "circuit", "both")
STOPS = (1800, 7200, 10800, 14400, 18000, 21600, 25200, 28800, 32400, 36000)
TRANSFERS = (1800, 7200, 14400, 36000)
FOLLOW = {1800: 7200, 7200: 10800, 14400: 18000}
REPLAY = ("1", "2", "3", "4", "5", "6", "intact_start", "intact", "ongoing_start", "ongoing")
BASE = moderate.screen.HEADER[5:18]
AUDIT = "checked paired up down both neither".split()
NEWBORNS = ("sampled opposed_gain opposed_loss improved impaired before after uptake_up uptake_down").split()
CENSUS = ("sex mature edges balance health ages stock waste impact uptake4 uptake5 uptake6 uptake7 "
          "wdl jungle life bias energy_slope food_slope waste_slope network_het native_het trait_het "
          "opposed gain exact aligned probe_up probe_down responsive reverse").split()
WHEAD = ["seed","host","arm","stop","clock","start_alive",*BASE,"native",*AUDIT,*NEWBORNS,*CENSUS]
AHEAD = ["seed","host","arm","stop","receiver","available","mode",*BASE]


def keys(i, pilot):
    if pilot:
        return 1050000013+2111*i, 1060000019+2179*i, 1060000019+2179*((i+1)%4)
    return *moderate.seeds(i)[:2], 1240000031+2203*i


def reference(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != ARCHIVE:
        raise ValueError("unexpected moderate.csv digest")
    moderate.load(path)
    with path.open() as f:
        rows = [r for r in csv.reader(f) if r[4] in REPLAY]
    return [rows[10*i:10*i+10] for i in range(moderate.N)]


def as_record(header, values):
    if len(values) != len(header):
        raise ValueError(f"expected {len(header)} fields, found {len(values)}")
    x = {k: v if k in ("arm","mode") else int(v) for k,v in zip(header,values)}
    if any(v < 0 for k,v in x.items() if isinstance(v,int) and k not in
           ("before","after","bias","energy_slope","food_slope","waste_slope")):
        raise ValueError("unexpected negative field")
    return x


def check_metrics(x, previous, steps):
    if (x["ticks"] > steps or (x["alive"] and x["ticks"] != steps)
            or bool(x["ticks"]) != bool(previous and steps)
            or x["alive"] > min(512,previous+x["births"])
            or x["breeders"] > x["births"] or x["mutations"] > 72*x["births"]
            or not 2*x["births"] <= x["decisions"] <= 512*x["ticks"]
            or not x["bad"] <= x["risky_attempts"] <= min(x["bad_sites"], x["gathers"])
            or x["good"] > x["gathers"]-x["risky_attempts"]
            or max(x["bad_sites"], x["gathers"]) > x["decisions"]
            or not x["good"] <= x["earned"] <= 7*x["good"]
            or not x["bad"] <= x["lost"] <= 7*x["bad"]):
        raise ValueError("invalid demographic, timing or harvest counts")


def check_window(x, previous, steps):
    check_metrics(x, previous["alive"], steps)
    n = x["alive"]
    if (x["start_alive"] != previous["alive"] or x["clock"] != previous["clock"]+x["ticks"]
            or x["native"] > 256*x["births"]
            or (x["arm"] not in ("native","both") and x["native"])
            or (x["arm"] not in ("circuit","both") and x["mutations"])
            or x["paired"] != x["checked"] or x["paired"] > x["decisions"]
            or sum(x[k] for k in AUDIT[2:]) != x["paired"]):
        raise ValueError("invalid chronology, mutations or live probe")
    m = x["sampled"]
    if (m > x["births"] or x["improved"]+x["impaired"] > m
            or x["opposed_gain"]+x["opposed_loss"] > m or x["uptake_up"]+x["uptake_down"] > m
            or max(abs(x["before"]),abs(x["after"])) > 40*m
            or (not x["native"] and (x["uptake_up"] or x["uptake_down"]))
            or (not x["mutations"] and (x["opposed_gain"] or x["opposed_loss"]))
            or (not (x["native"] or x["mutations"]) and
                (x["improved"] or x["impaired"] or x["before"] != x["after"]))):
        raise ValueError("invalid matched newborn sample")
    if (sum(x[f"uptake{k}"] for k in range(4,8)) != n or max(x["mature"],x["sex"]) > n
            or x["edges"] > 2*x["mature"] or x["network_het"] > 36*n
            or x["native_het"] > 112*n or x["trait_het"] > 16*n
            or not x["aligned"] <= min(x["gain"],x["exact"]) <= max(x["gain"],x["exact"]) <= x["opposed"] <= n
            or x["probe_up"]+x["probe_down"] > 40*n or x["responsive"]+x["reverse"] > n
            or (not n and any(x[k] for k in CENSUS))):
        raise ValueError("invalid census")


def validate(rows, key, expected):
    seed, host, assay = key
    replay = [r for r in rows if r[0] not in ("A","W")]
    if replay != expected or [r[4] for r in replay] != list(REPLAY):
        raise ValueError(f"source or historical trajectory mismatch at {seed}")
    windows, assays = {}, {}
    for row in rows:
        if row[0] not in ("A","W"):
            continue
        x = as_record(WHEAD if row[0]=="W" else AHEAD, row[1:])
        if (x["seed"],x["host"]) != (seed,host):
            raise ValueError("incorrect origin")
        k = x["arm"], x["stop"]
        table = windows
        if row[0]=="A":
            table = assays
            k = (*k,x["mode"])
        if k in table:
            raise ValueError("duplicate observation")
        table[k] = x
    expected_w = [("start",0)] + [(a,t) for a in ARMS for t in STOPS]
    expected_a = [("start",0,k) for k in ("own","flat")] + [
        (a,t,k) for a in ARMS for t in TRANSFERS
        for k in (("own","flat","pause") if t in FOLLOW else ("own","flat"))]
    if list(windows) != expected_w or list(assays) != expected_a:
        raise ValueError("incomplete or unordered observations")
    baseline = windows["start",0]
    check_window(baseline, {"alive":256,"clock":0}, 0)
    if baseline["alive"] != 256:
        raise ValueError("incorrect founder count")
    for arm in ARMS:
        old = baseline
        for t in STOPS:
            x = windows[arm,t]
            check_window(x,old,t-old["stop"])
            old = x
    for (arm,t), row in zip((("neither",1800),("neither",7200),("both",1800),("both",7200)), replay[6:]):
        if [windows[arm,t][k] for k in BASE] != list(map(int,row[5:18])):
            raise ValueError("recorded window disagrees with archive")
    for (arm,t,k), x in assays.items():
        donor = windows[arm,t]["alive"]
        if x["available"] != donor or x["receiver"] != (host if k=="pause" else assay) or x["mutations"]:
            raise ValueError("wrong donor, receiving host or assay mutation")
        initial = donor if k=="pause" else (256 if donor else 0)
        check_metrics(x,initial,5400 if t==1800 else 3600)
        if k=="pause" and arm=="neither" and any(x[v] != windows[arm,FOLLOW[t]][v] for v in BASE):
            raise ValueError("in-place control changed the unmutated trajectory")
    return replay, windows, assays


def source_hashes():
    native = HERE.parents[4]/"engine/perf/cuda_full_evolution_v2/native"
    files = [HERE/"study.cpp", HERE/"census.hpp", HERE/"run.py",
             HERE.parent/"moderate.cpp", HERE.parent/"sense.hpp", HERE.parent/"report.hpp",
             HERE.parents[1]/"model.hpp", HERE.parents[1]/"flux.hpp", HERE.parents[2]/"w32_study.hpp",
             native/"full_evolution_v2.cu", native/"serial_host_v1.hpp"]
    return {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}


def run(root, jobs, pilot, archive):
    root.mkdir(exist_ok=True, parents=True)
    identity = root/"sources.json"
    provenance = dict(files=source_hashes(), pilot=pilot, input=None if pilot else ARCHIVE)
    if identity.exists():
        if json.loads(identity.read_text()) != provenance:
            raise ValueError("different experiment or source revision")
    elif any(root.iterdir()):
        raise ValueError("use a new directory")
    else:
        identity.write_text(json.dumps(provenance, indent=2)+"\n")
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        exe = Path(tmp).resolve()/"study"
        prior = exe.with_name("prior")
        subprocess.run(moderate.screen.FLAGS+[HERE/"study.cpp","-o",exe],check=True)
        if pilot:
            subprocess.run(moderate.screen.FLAGS+[HERE.parent/"moderate.cpp","-o",prior],check=True)

        def one(i):
            key = keys(i,pilot)
            path = root/f"{i:03}.csv"
            if pilot:
                prior_out = subprocess.check_output([prior],text=True,input=f"{key[0]} {key[1]} 8 8\n")
                control = list(csv.reader(prior_out.splitlines()))
                moderate.validate((*key[:2],8,8),control)
                expected = [r for r in control if r[4] in REPLAY]
            else:
                expected = archive[i]
            text = path.read_text() if path.exists() else subprocess.check_output(
                [exe],text=True,input=" ".join(map(str,key))+"\n")
            validate(list(csv.reader(text.splitlines())),key,expected)
            if not path.exists():
                tmp = path.with_suffix(".part")
                tmp.write_text(text)
                tmp.replace(path)
            return i

        start = time.monotonic()
        count = 4 if pilot else moderate.N
        with ThreadPoolExecutor(jobs) as pool:
            for i in pool.map(one,range(count)):
                print(f"{i+1}/{count} origins validated in {time.monotonic()-start:.1f}s",flush=True)


def read(root, pilot, archive):
    windows, assays, old = [], [], []
    for i in range(4 if pilot else moderate.N):
        with (root/f"{i:03}.csv").open() as f:
            rows = list(csv.reader(f))
        expected = [r for r in rows if r[0] not in ("A","W")] if pilot else archive[i]
        replay, w, a = validate(rows,keys(i,pilot),expected)
        old.extend(replay)
        windows.append(w)
        assays.append(a)
    for name, header, blocks in (("windows",WHEAD,windows),("assays",AHEAD,assays)):
        with (root/f"{name}.csv").open("w",newline="") as f:
            writer = csv.DictWriter(f, fieldnames=header, lineterminator="\n")
            writer.writeheader()
            for block in blocks:
                writer.writerows(block.values())
    with (root/"agreement.csv").open("w",newline="") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow(moderate.screen.HEADER)
        writer.writerows(old)
    return windows, assays


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--jobs",type=int,default=2,choices=(1,2))
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument("--pilot",action="store_true")
    group.add_argument("--reference",type=Path)
    args=p.parse_args()
    evidence=None if args.pilot else reference(args.reference)
    run(args.root,args.jobs,args.pilot,evidence)
    read(args.root,args.pilot,evidence)
