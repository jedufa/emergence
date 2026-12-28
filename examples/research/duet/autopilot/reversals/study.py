"""Repeat the first qualifying duration reversals on a frozen block of shared food fields."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
import argparse
import csv
import json
import tempfile

from prospect.build import ROOT, sha, source_id
from prospect.panel import inputs, fixed_file
from prospect.sim import require, read_data, write_data, encode
from prospect.survey import tabulate
from recovery.observe import Meter, compile_exe, verify, TIMES
from reliability import Journal
from .policy import GRID, fields, select, classify, summarize

SOURCES = ("reversals/PLAN.md", "reversals/policy.py", "reversals/study.py",
           "prospect/sim.py", "prospect/panel.py", "prospect/survey.py",
           "recovery/observe.py", "recovery/observations.hpp",
           "temporal/worker.py", "temporal/pulse.hpp", "reliability/journal.py")


def details(record, entry, f, t):
    measured = verify(record, entry, f, t)
    return dict(**measured, frames=record["frames"], sha256=sha(encode(record)))


def prepare(source, release, index):
    """Match original fields back to the underlying survey and recovery measurements."""
    require(GRID == TIMES, "recovery grid drift")
    rows = inputs(source)
    survey_id = sha((source/"origins.csv").read_bytes())
    report = json.loads((release/"report.json").read_bytes())
    selected = report["selected"]
    directory = release/"journal"
    head = json.loads((directory/"journal.json").read_bytes())["head"]
    spec = head["spec"]
    parent = spec["design"]
    require(parent["source"] == source_id() and survey_id == parent["survey"], "different recovery input")
    require(selected == parent["selected"] and len(selected) == len(set(selected)), "selection mismatch")
    new_keys = fields(index)
    reserved = set(parent["fields"]) | {r["seed"] for r in rows}
    require(not reserved.intersection(new_keys), "overlapping field key")
    grids = {s:{} for s in selected}
    base = {s:read_data(source/"data"/f"{s}.z") for s in selected}
    csv_path = release/"responses.csv"
    by_key = {}
    if csv_path.is_file():
        with csv_path.open(newline="") as stream:
            for r in csv.DictReader(stream):
                if int(r["origin"]) != int(r["field"]):
                    continue
                key = int(r["origin"]), int(r["duration"])
                require(key not in by_key, "duplicate original pulse")
                by_key[key] = r
    require(set(by_key) == {(s,t) for s in selected for t in GRID}, "incomplete original grid")
    with Journal(directory, parent, spec["budget"], readonly=True) as db:
        require(not db.pending() and db.used == report["executions"], "unfinished recovery")
        if selected:
            controls, pulses = db.get("controls"), db.get("pulses")
        for s in selected:
            original = {}
            for t in (0,14400,*GRID):
                name = f"{s}_{s}_{t}"
                raw = read_data(release/"records"/(name+".z"))
                v = details(raw, base[s]["start"], s, t)
                original[t] = v
                if t in (0,14400):
                    require(v == controls[name] and raw["branch"] == base[s]["branches"][int(bool(t))],
                            "control disagreement")
                else:
                    n = GRID.index(t)
                    ref = original[14400]["frames"]
                    require(v == pulses[name] and v["frames"][:n+1] == ref[:n+1], "recovery prefix drift")
                    r = by_key[s,t]
                    require(all(int(r[k]) == v[k] for k in ("end","ticks","decisions","altered"))
                            and all(int(r[k]) == x for k,x in ref[n].items()), "original pulse summary drift")
                    grids[s][t] = v["end"]
            require(original[0]["end"] and not original[14400]["end"], "bad original controls")
    expected = {str(t):[sum(bool(g[t]) for g in grids.values()),len(selected)] for t in GRID}
    require(report["original"]["by_duration"] == expected, "recovery totals differ")
    candidates, chosen = select(grids)
    schedule = [[p["origin"], f, t] for f in new_keys for p in chosen for t in (0,14400,p["short"],p["long"])]
    plan = dict(index=index, source=source_id(), survey=survey_id,
                report=sha((release/"report.json").read_bytes()), recovery_tip=head["tip"],
                responses=sha(csv_path.read_bytes()) if csv_path.is_file() else None,
                rules={name:sha((ROOT/name).read_bytes()) for name in SOURCES},
                starts=len(rows), entrants=sum(bool(r["living"]) for r in rows),
                discovery_origins=selected, candidates=candidates, selected=chosen,
                fields=new_keys, schedule=schedule)
    return plan, {r["origin"]:base[r["origin"]]["start"] for r in chosen}


def row(pair, f, values):
    arms = [values[t] for t in (0,14400,pair["short"],pair["long"])]
    for t in (pair["short"], pair["long"]):
        n = GRID.index(t) + 1
        require(values[t]["frames"][:n] == values[14400]["frames"][:n], "pulse diverged before release")
    endpoints = [a["end"] for a in arms]
    control, order = classify(*endpoints)
    return dict(origin=pair["origin"], field=f, short=pair["short"], long=pair["long"],
                intact=endpoints[0], sustained=endpoints[1], short_end=endpoints[2], long_end=endpoints[3],
                control=control, order=order, short_at_release=arms[2]["release"],
                long_at_release=arms[3]["release"], ticks=sum(a["ticks"] for a in arms),
                decisions=sum(a["decisions"] for a in arms))


def report_for(plan, rows):
    selected = plan["selected"]
    expected = {(p["origin"], f) for p in selected for f in plan["fields"]}
    require(len(rows) == len(expected) and {(r["origin"], r["field"]) for r in rows} == expected,
            "incomplete repeat contexts")
    per_origin = {str(p["origin"]):dict(**p, **summarize([r for r in rows if r["origin"] == p["origin"]]))
                  for p in selected}
    return dict(status="complete" if selected else "no_original_reversal", index=plan["index"],
                plan_sha256=sha(encode(plan)), starts=plan["starts"], entrants=plan["entrants"],
                discovery_origins=len(plan["discovery_origins"]), original_reversals=len(plan["candidates"]),
                selected_origins=len(selected), shared_fields_used=len(plan["fields"]) if selected else 0,
                executions=len(plan["schedule"]), per_origin=per_origin, **summarize(rows))


def run(source, release, out, index, jobs=2, audit=False, plan_only=False):
    require(1 <= jobs <= 16 and not (audit and plan_only), "invalid execution options")
    plan, entries = prepare(source, release, index)
    keys = plan["fields"]
    chosen = plan["selected"]
    if not audit:
        for sibling in out.parent.glob("*/plan.json"):
            if sibling.parent != out:
                previous = json.loads(sibling.read_bytes())
                require(not set(keys).intersection(previous.get("fields", [])), "reused field block")
    raw = out/"records"
    with Journal(out/"journal", plan, len(plan["schedule"]), readonly=audit) as db, ExitStack() as stack:
        fixed_file(out/"plan.json", encode(plan)+b"\n", audit)
        print(out.name, "frozen", sha(encode(plan)), "pairs", chosen, flush=True)
        if plan_only:
            return plan
        scheduled = {f"{s}_{f}_{t}" for s,f,t in plan["schedule"]}
        existing = {p.stem for p in raw.glob("*.z")}
        require(existing <= scheduled, "unknown record")
        started = set(db.keys()) | set(db.pending())
        require(all("field-"+key.split("_")[1] in started for key in existing), "unreserved observation")
        exe = None
        if not audit and scheduled - existing:
            require(not (out/"report.json").exists(), "final report exists but records are missing")
            raw.mkdir(exist_ok=True)
            exe = Path(stack.enter_context(tempfile.TemporaryDirectory()))/"meter"
            print("compiled", compile_exe(exe), flush=True)
        workers = {}
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=jobs))
        def collect_one(pair, field, live):
            s = pair["origin"]
            measured = {}
            for t in (0,14400,pair["short"],pair["long"]):
                path = raw/f"{s}_{field}_{t}.z"
                if not path.is_file():
                    require(live and not audit and exe is not None, "missing observation")
                    if s not in workers:
                        w = Meter(exe, s).__enter__()
                        workers[s] = w
                        require(w.start == entries[s], "development replay disagreement")
                    write_data(path, workers[s].measure(field,t))
                measured[str(t)] = details(read_data(path), entries[s], field, t)
            row(pair,field,{int(t):v for t,v in measured.items()})
            return measured
        rows, completed = [], []
        try:
            for f in (keys if chosen else []):
                key = f"field-{f}"
                def batch():
                    work = {str(p["origin"]):pool.submit(collect_one,p,f,True) for p in chosen}
                    return {k:v.result() for k,v in work.items()}
                result = db.run(key, 4*len(chosen), completed.copy(),
                                "Check both controls and the selected two pulses on this shared field", batch)
                require(set(result) == {str(p["origin"]) for p in chosen}, "extra origin")
                for p in chosen:
                    v = collect_one(p,f,False)
                    require(result[str(p["origin"])] == v, "frozen measurements differ")
                    rows.append(row(p,f,{int(t):x for t,x in v.items()}))
                completed.append(key)
                print(out.name, key, db.used, "branches", [r["order"] for r in rows[-len(chosen):]], flush=True)
        finally:
            pool.shutdown(wait=True)
            for w in workers.values():
                w.close()
        require(db.keys()==completed and not db.pending() and db.remaining==0, "unfinished ledger")
        require({p.stem for p in raw.glob("*.z")}==scheduled, "raw coverage mismatch")
        report = report_for(plan, rows)
        fixed_file(out/"fields.csv", tabulate(rows) if rows else b"", audit)
        fixed_file(out/"report.json", encode(report)+b"\n", audit)
        print(out.name, report["status"], report["all"], report["by_control"]["matched"], flush=True)
        return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("release",type=Path)
    cli.add_argument("out",type=Path)
    cli.add_argument("--index",type=int,required=True)
    cli.add_argument("--jobs",type=int,default=2)
    action = cli.add_mutually_exclusive_group()
    action.add_argument("--audit",action="store_true")
    action.add_argument("--plan-only",action="store_true")
    run(**vars(cli.parse_args()))
