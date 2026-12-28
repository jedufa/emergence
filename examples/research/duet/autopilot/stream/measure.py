"""Portable measurement driver for Linux, Python 3.10+ and a C++17 g++ compiler."""
from __future__ import annotations

import argparse
import collections
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import tempfile

from .bench import BURST, RING, SLOT_BYTES, LANES, saturation, paced, reference_hash
from .reader import FLAGS, HERE, Native, python_reader
from .wire import ROOT, describe, load, require, sha

RATES = (1_500_000, 3_000_000, 9_000_000)
P99_MS = 100
TRIALS = 3
PROFILES = ("mixed", "entrants", "early")
SOURCE_FILES = ("stream/wire.py", "stream/bench.py", "stream/reader.py", "stream/scan.cpp",
                "stream/measure.py", "baseline/engine.py", "baseline/columns.json",
                "prospect/build.py", "prospect/sim.py", "prospect/survey.py", "prospect/native.cpp")


def prepare(roots):
    packets, sources = load(roots)
    groups = dict(mixed=packets, entrants=[p for p in packets if p.entered],
                  early=[p for p in packets if not p.entered])
    require(all(groups.values()), "Need both entrants and early losses")
    design = dict(version=1, sources=sources,
                  profiles={k:describe(p) for k,p in groups.items()},
                  software={k:sha((ROOT/k).read_bytes()) for k in SOURCE_FILES}, flags=FLAGS,
                  rates=RATES, trials=TRIALS, producers=LANES, burst=BURST, slots=RING,
                  slot_bytes=SLOT_BYTES, target_ms=P99_MS)
    return groups,design


def cases():
    # Keep order explicit. Rotate the first profile and observer in each pass.
    for trial in range(TRIALS):
        profiles = PROFILES[trial:] + PROFILES[:trial]
        for group in profiles:
            # Cost of processing reconstructed records with no queue or artificial delay.
            for scanner, batch, copies in (("python",0,1), ("native",0,8), ("native",BURST,2)):
                yield (trial, group, scanner, batch, copies, 0, BURST)
            if group == "mixed":
                yield (trial, group, "native", 1, 1, 0, BURST)
        for rate in RATES[trial:] + RATES[:trial]:
            for group in profiles:
                variants = (("python",0), ("native",0), ("native",BURST))
                for scanner, batch in variants[trial:] + variants[:trial]:
                    yield (trial, group, scanner, batch, 4 if group=="early" else 1, rate, BURST)
        # One-at-a-time arrivals vs six synchronized producers, same mixed corpus.
        yield (trial, "mixed", "native", 0, 1, 9_000_000, 1)
        yield (trial, "mixed", "native", 1, 1, 9_000_000, BURST)


def case(spec):
    return dict(zip(("trial", "profile", "reader", "sync_every", "passes", "target", "group_size"),spec))


def enough(row):
    return (row["blocked_frames"] == 0 and row["drain_ms"] <= P99_MS
            and row["due_to_ack_ms"]["p99"] <= P99_MS)


def summarize(rows):
    by_key = collections.defaultdict(list)
    for row in rows:
        k = tuple(row["case"][name]
            for name in ("profile","reader","sync_every","target","group_size"))
        by_key[k].append(row["measurement"])
    result = []
    for (profile, reader, sync, target, group), runs in sorted(by_key.items()):
        def med(key):
            return round(statistics.median(r[key] for r in runs),3)
        s = dict(profile=profile, reader=reader, sync=sync, target=target, group=group,
                 trials=len(runs), median_equivalent_ticks_s=med("equivalent_ticks_s"),
                 median_rows_s=med("rows_s"), median_entries_s=med("entries_s"),
                 median_input_MB_s=med("input_MB_s"),
                 observer_cpu_ms_per_1000=round(1000*med("observer_cpu_ms")/med("starts"),3))
        if target:
            s.update(clean_trials=sum(map(enough,runs)),
                     median_p99_ms=statistics.median(r["due_to_ack_ms"]["p99"] for r in runs),
                     worst_p99_ms=max(r["due_to_ack_ms"]["p99"] for r in runs),
                     worst_drain_ms=max(r["drain_ms"] for r in runs),
                     peak_ring=max(r["ring_peak"] for r in runs),
                     peak_backlog=max(r["scheduled_peak"] for r in runs),
                     blocked=sum(r["blocked_frames"] for r in runs))
        result.append(s)
    return result


def dumps(x):
    return json.dumps(x, sort_keys=True, indent=2, allow_nan=False)+"\n"


def audit(report, groups, design):
    require(dumps(report["design"])==dumps(design), "changed source, input or design")
    records = report["trials"]
    require(len(records)==len(list(cases())), "incomplete measurement set")
    digests = {}
    for spec, trial in zip(cases(), records, strict=True):
        require(case(spec)==trial["case"], "changed trial schedule")
        i,group,reader,batch,copies,rate,burst=spec
        x=trial["measurement"]
        a=design["profiles"][group]
        if (group,copies) not in digests:
            digests[group,copies] = reference_hash(groups[group]*copies)
        require(x["verified_digest"]==digests[group,copies], "record or decision mismatch")
        for k,ref in (("starts","starts"),("ticks","world_ticks"),("input_bytes","bytes"),
                      ("rows","rows"),("zero_tick_rows","zero_tick_rows")):
            require(x[k]==a[ref]*copies,"record count mismatch")
        require(x["fsyncs"]==((x["starts"]+batch-1)//batch if batch else 0), "flush count")
        require(x["stored_bytes"]==(x["input_bytes"]+x["starts"]*257 if batch else 0),"stored size")
        require(x["elapsed_ms"]>0 and x["observer_cpu_ms"]>0 and
                abs(x["equivalent_ticks_s"]*x["elapsed_ms"]/1000-x["ticks"]) <=
                2+x["equivalent_ticks_s"]*0.00000051+x["elapsed_ms"]/1900, "throughput mismatch")
        if rate:
            require(x["rate"]==rate and x["burst"]==burst and 0<x["ring_peak"]<=RING,
                    "bad pacing or queue")
            require(abs(x["planned_ms"] - 1000*x["ticks"]/rate)<0.001 and
                    abs(x["drain_ms"]+x["planned_ms"]-x["elapsed_ms"])<0.002, "pacing mismatch")
            for name in ("late_to_submit_ms", "due_to_ack_ms"):
                vals = [x[name][p] for p in ("p50","p95","p99","p100")]
                require(vals == sorted(vals) and vals[0]>=0, "latency order")
    require(report["summary"]==summarize(records), "aggregate mismatch")


def measure(groups, design, folder):
    host = dict(os=platform.system(),machine=platform.machine(),python=platform.python_version(),
                compiler=subprocess.check_output(["g++","-dumpfullversion"], text=True).strip(),
                logical_cpus_available=len(os.sched_getaffinity(0)), worker_processes=1, feeder_processes=1,
                wall_clock="perf_counter_ns",cpu_clock="process_time_ns")
    rows = []
    specs = list(cases())
    with tempfile.TemporaryDirectory(dir=folder) as td:
        scanners = dict(python=python_reader, native=Native(td))
        for p in groups["mixed"]:
            require(scanners["native"](p.blob)==p.expected,"native preflight drift")
        for n,spec in enumerate(specs,1):
            t,profile,reader,batch,copies,rate,group=spec
            fn = scanners[reader]
            packets = groups[profile]*copies
            if rate:
                metrics = paced(td, packets, fn, rate, batch, group)
            else:
                metrics = saturation(td, packets, fn, batch)
            rows.append(dict(case=case(spec), measurement=metrics))
            print(n, "/", len(specs), *spec, "rate", metrics["equivalent_ticks_s"],
                  "p99 ms",metrics.get("due_to_ack_ms",{}).get("p99"),flush=True)
    return dict(design=design, host=host, trials=rows, summary=summarize(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+", help="Completed survey folders")
    parser.add_argument("--results",type=Path,default=HERE/"measurements.json")
    parser.add_argument("--audit",action="store_true",help="Recompute digests and metrics, never write")
    args = parser.parse_args()
    require(args.audit or not args.results.exists(), "Use a fresh destination")
    groups,design = prepare(args.paths)
    if args.audit:
        report = json.loads(args.results.read_text())
    else:
        report = measure(groups,design,args.results.parent)
    audit(report,groups,design)
    if not args.audit:
        with args.results.open("x") as f:
            f.write(dumps(report))
    print("Verified",len(report["trials"]),"trials",flush=True)


if __name__=="__main__":
    main()
