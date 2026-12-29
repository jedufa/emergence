"""Read-only, whole-block Investigator review of two matched D4 CPU arms."""
import argparse
import csv
import io
import json
from pathlib import Path
import re

from .describe import decode, summarize
from .expansion.check import block
from .review import assist, blind, measure, require
from .run import STATES

STATIC, MOVING = "combined", "rotating_scattered"
ARMS = (STATIC, MOVING)
STAGES = {"at2400": 2400, "at4800": 4800, "entry_active": 57600, "active": 72000}
COUNTS = """ticks active births decisions paid challenge_ticks challenge_births sampled lag7_changes
rest move1 move2 move3 move4 gathers attack_attempts earned lost empty risk good bad revisits returns
returning_yield repeated_yield sites relocated gathers_after_good after_good gathers_after_bad after_bad
probes different favors avoids at2400 at4800 entry_active entry_units entry_loops memory_changes
gather_rest_changes immediate_gain immediate_loss max_depth max_active births_with_memory first_memory
low_stock negative_experiences alterations""".split()
FRAMES = [name.replace(".", "_") + "_sha256" for name in STATES]
SIGNED = {"repeated_yield", "returning_yield"}


def physical(row):
    """Bounds and conservation checks on an intact report. No native file access."""
    x = decode(row)
    t, d, peak = x["ticks"], x["decisions"], x["max_active"]
    # One processing fee at most per decision, including pooled billing.
    # Each birth needs a disjoint mutual pair among at most 512 actors.
    # All 256 founders act on tick zero. The native lifespan ceiling is
    # 511, so even the fatal tick gives at most 512 decisions per life.
    # No founder can reach 2,400 and no entrant can reach 72,000.
    developmental_births = x["births"] - x["challenge_births"]
    require(all(x[k] >= 0 for k in COUNTS if k not in SIGNED)
            and 1 <= t <= 72000 and t+255 <= d <= min(peak*t, 512*(256+x["births"]))
            and x["paid"] <= d
            and 256 <= peak <= min(512, 256+x["births"])
            and all(x[k] <= min(peak, developmental_births) and bool(x[k]) == (t > tick)
                    for k, tick in STAGES.items()
                    if k != "active")
            and x["active"] <= min(peak, x["challenge_births"]) and (not x["active"] or t == 72000)
            and x["challenge_births"] <= min(x["births"], 256*x["challenge_ticks"])
            and x["max_depth"] <= x["births"] <= d//2, "population or phase counters")
    require(x["good"] <= x["earned"] <= 7*x["good"]
            and x["bad"] <= x["lost"] <= 7*x["bad"]
            and x["sites"] + x["revisits"] <= x["good"]+x["bad"]
            and x["returns"] <= min(x["revisits"], x["relocated"])
            and abs(x["returning_yield"]) <= 7*x["returns"]
            and abs(x["repeated_yield"]-x["returning_yield"]) <= 7*(x["revisits"]-x["returns"])
            and x["low_stock"] <= d, "harvest or movement counters")
    # Audits run at absolute ticks 7,26,... during development only.
    checks = (min(t, 57600) + 11)//19
    require(checks <= x["sampled"] <= min(d, peak*checks)
            and x["lag7_changes"] <= x["sampled"]
            and x["favors"]+x["avoids"] <= x["different"] <= x["probes"] <= x["sampled"]
            and x["immediate_gain"]+x["immediate_loss"] <= 8*x["gather_rest_changes"]
            and x["entry_loops"] <= x["entry_units"] <= 6*x["entry_active"]
            and x["births_with_memory"] <= x["births"] and x["first_memory"] <= t
            and (x["births_with_memory"] or not (x["entry_units"] or x["memory_changes"] or x["different"]))
            and not x["alterations"], "private effects or probe counters")
    required = {"state1_sha256": x["at4800"], "state3_sha256": x["entry_active"]}
    for k in FRAMES:
        require(re.fullmatch("[0-9a-f]{64}", row[k]) if required.get(k, True) else not row[k],
                "frame coverage " + k)
    for k, stage in (("entry", "entry_active"), ("normal", "active")):
        require((row[k + "_prior_sha256"] != assist.digest(b"")) == bool(x[stage]),
                "prior frame occupancy")
    return x


def read_panel(raw, fields):
    src = csv.DictReader(io.StringIO(raw.decode()), strict=True)
    names = src.fieldnames or []
    require(len(names) == len(set(names)) and set(names) == {"seed", "field", "arm", *COUNTS, *FRAMES},
            "expected complete D4 world columns")
    panel = {s: {} for s in fields}
    for row in src:
        require(None not in row and None not in row.values(), "ragged result")
        seed, arm = int(row["seed"]), row["arm"]
        require(fields.get(seed) == int(row["field"]) and arm in ARMS and arm not in panel[seed],
                "duplicate or unassigned result")
        panel[seed][arm] = physical(row)
    require(all(len(pair) == 2 for pair in panel.values()), "incomplete pair")
    return panel


def signals(x):
    # Denominators differ. Zero opportunities are distinct from balanced responses.
    return {"immediate": [x["immediate_gain"]-x["immediate_loss"], x["gather_rest_changes"]],
            "lag3": [x["favors"]-x["avoids"], x["probes"]],
            "return": [x["returning_yield"], x["returns"]]}


def diagnose(panel, fields, blind_order):
    arms, contrasts, nominations = {}, {}, {}

    def nominate(seed, reason):
        nominations.setdefault(seed, []).append(reason)

    for phase in STAGES:
        moving, fixed = ({s: int(p[a][phase] > 0) for s, p in panel.items()}
                         for a in (MOVING, STATIC))
        forecast = measure(moving, fixed)
        contrasts[phase] = dict(assist.contrast(moving, fixed, None, False),
                                static_predicts_moving=forecast)
        if phase == "active":
            for label, group in (("rotating only", "misses"), ("static only", "false_alarms")):
                cases = forecast[group]
                if cases:
                    nominate(max(cases, key=lambda s: abs(panel[s][MOVING]["ticks"]
                                                           - panel[s][STATIC]["ticks"])), label)

    for arm in ARMS:
        rows = [p[arm] for p in panel.values()]
        by_seed = {s: signals(p[arm]) for s, p in panel.items()}
        events = {}
        for key in signals(rows[0]):
            eligible = {s: v[key][0] for s, v in by_seed.items() if v[key][1]}
            counts = dict(ineligible=len(fields)-len(eligible), zero=sum(v == 0 for v in eligible.values()))
            for label, sign in (("positive", 1), ("negative", -1)):
                hits = [s for s, v in eligible.items() if sign*v > 0]
                counts[label] = hits
                if hits:
                    nominate(max(hits, key=lambda s: sign*eligible[s]), f"{arm} {key} {label}")
            events[key] = counts
        arms[arm] = dict(summarize(rows), events=events)

    for key in ("ticks", "births"):
        gaps = {s: abs(p[MOVING][key]-p[STATIC][key]) for s, p in panel.items()}
        if any(gaps.values()):
            nominate(max(gaps, key=gaps.get), "largest absolute change in " + key)
    nominate(blind_order[0], "blind audit")
    followup = []
    for s, reasons in nominations.items():
        pair = {a: dict(ticks=x["ticks"], active=x["active"], entry=x["entry_active"],
                        births=x["births"], signals=signals(x)) for a, x in panel[s].items()}
        followup.append(dict(seed=s, field=fields[s], reasons=reasons, blind_rank=blind_order.index(s)+1,
                             observations=pair))
    return dict(arms=arms, contrasts=contrasts, followup=followup)


def allocation(assignments):
    spec = assist.load(assignments.parent / "spec.json")
    manifest = assist.verify(assignments.parent, spec)
    seeds, fields, arms = assist.design(spec)
    require(assignments.name == "assignments.csv" and spec["backend"] == "cpu"
            and set(arms) == set(ARMS) and set(seeds).isdisjoint(fields)
            and (spec.get("prefix", 57600), spec.get("ticks", 14400)) == (57600, 14400),
            "expected matched D4 CPU pair")
    if spec["name"] in {block(i)["name"] for i in range(16)}:
        require(any(spec == block(i) for i in range(16)), "expansion block drift")
    field_map = dict(zip(seeds, fields))
    order = sorted(seeds, key=lambda s: blind({"seed": s}))
    return field_map, dict(plan=spec["name"], manifest_sha256=manifest, founders=len(seeds),
                           acquisition_order=list(seeds), blind_order=order)


def review(assignments, results):
    fields, design = allocation(assignments)
    raw = results.read_bytes()
    panel = read_panel(raw, fields)
    return dict(schema="duet.d4.paired.v1", **design, results_sha256=assist.digest(raw),
                **diagnose(panel, fields, design["blind_order"]),
                scope="Exploratory rotating minus static. Report checks only. No causal inference.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("assignments", type=Path)
    cli.add_argument("results", type=Path, nargs="?")
    cli.add_argument("--blind-only", action="store_true")
    args = cli.parse_args()
    if args.blind_only == bool(args.results):
        cli.error("supply either a results table or --blind-only")
    report = allocation(args.assignments)[1] if args.blind_only else review(args.assignments, args.results)
    print(json.dumps(report, sort_keys=True, indent=2))
