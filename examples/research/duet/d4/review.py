"""Audit a frozen D4 panel and nominate two origins for diagnostic copies.

Run from the checkout with python3 -BS -m examples.research.duet.d4.review
PATH/assignments.csv RESULTS.csv. The assignment's Assist manifest and spec
must be beside it. Results contain executed ticks, including early stops.
No selected case feeds back into the reference worlds.
"""
import argparse
import csv
import io
import json
from pathlib import Path
from statistics import median
import sys

from tools.assist import research as assist
from tools.assist.research import require

# The standalone Investigator uses sibling imports. No native build or staging.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "autopilot"))
try:
    from finder.run import measure
    from prospect.policy import blind
finally:
    sys.path.pop(0)


ARMS = ("baseline", "regeneration", "hidden", "combined")
COUNTS = ("ticks active births decisions gathers earned lost revisits returns "
          "probes different favors avoids").split()


def read_panel(raw, fields):
    src = csv.DictReader(io.StringIO(raw.decode("utf-8")), strict=True)
    names = src.fieldnames or []
    require(len(names) == len(set(names)) and {"seed", "field", "arm", *COUNTS} <= set(names),
            "missing or repeated result columns")
    panel = {a: {} for a in ARMS}
    for row in src:
        require(None not in row and None not in row.values(), "ragged result")
        s, a = int(row["seed"]), row["arm"]
        require(a in panel and s not in panel[a] and fields.get(s) == int(row["field"]),
                "duplicate or unassigned result")
        x = {k: int(row[k]) for k in COUNTS}
        t, d = x["ticks"], x["decisions"]
        require(min(x.values()) >= 0 and 1 <= t <= 72000 and t <= d <= 512*t
                and x["active"] <= 512 and (not x["active"] or t == 72000)
                and x["births"] <= d and x["returns"] <= x["revisits"] <= x["gathers"] <= d
                and x["favors"] + x["avoids"] <= x["different"] <= x["probes"] <= d,
                f"inconsistent counters for {s}/{a}")
        panel[a][s] = x
    require(all(rows.keys() == fields.keys() for rows in panel.values()), "incomplete panel")
    return panel


def nominate(panel, fields, forecast):
    """Prefer a missed survivor, then a false alarm. Keep an audit draw even at zero survival."""
    def delta(s, k):
        return panel["combined"][s][k] - panel["baseline"][s][k]

    order = sorted(fields, key=lambda s: blind({"seed": s}))
    if forecast["misses"]:
        reason, pool = "missed survivor", forecast["misses"]
    elif forecast["false_alarms"]:
        reason, pool = "unexpected loss", forecast["false_alarms"]
    else:
        reason, pool = "no survival, longevity or birth discrepancy", order
        for key in ("ticks", "births"):
            if any(delta(s, key) for s in order):
                reason = "largest absolute change in " + key
                break
    case = min(pool, key=lambda s: (-abs(delta(s, "ticks")), -abs(delta(s, "births")), s))
    audit = next(s for s in order if s != case)
    return [dict(seed=s, field=fields[s], reason=label, blind_rank=order.index(s)+1,
                 combined_minus_baseline={k: delta(s, k) for k in ("active", "ticks", "births")})
            for s, label in ((case, reason), (audit, "first blind rank excluding case"))]


def review(assignments, results):
    folder = assignments.parent
    spec = assist.load(folder / "spec.json")
    manifest = assist.verify(folder, spec)
    seeds, fields, arms = assist.design(spec)
    require(assignments.name == "assignments.csv" and spec["backend"] == "cpu"
            and set(arms) == set(ARMS) and len(seeds) >= 2
            and (spec.get("prefix", 57600), spec.get("ticks", 14400)) == (57600, 14400),
            "expected matched D4 CPU design")
    raw = results.read_bytes()
    field_map = dict(zip(seeds, fields))
    panel = read_panel(raw, field_map)
    alive = {a: {s: int(x["active"] > 0) for s, x in rows.items()} for a, rows in panel.items()}
    # The paired null predicts the combined outcome by copying its baseline.
    # This is a comparator for case finding, not an advance forecast.
    forecast = measure(alive["combined"], alive["baseline"])
    contrasts = [dict(left=l, right=r, **assist.contrast(alive[l], alive[r], len(spec["contrasts"]), True))
                 for l, r in spec["contrasts"]]
    summary = {}
    for a, rows in panel.items():
        summary[a] = dict(survived=sum(alive[a].values()),
                          reproducing=sum(x["births"] > 0 for x in rows.values()),
                          changed_choice=sum(x["different"] > 0 for x in rows.values()),
                          median_ticks=median(x["ticks"] for x in rows.values()),
                          totals={k: sum(x[k] for x in rows.values()) for k in COUNTS})
    return dict(manifest_sha256=manifest, results_sha256=assist.digest(raw),
                founders=len(seeds), arms=summary, survival_contrasts=contrasts,
                baseline_predicts_combined=forecast, followup=nominate(panel, field_map, forecast),
                scope="Exploratory paired survival at 72000. Assignment and counter checks only.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("assignments", type=Path)
    cli.add_argument("results", type=Path)
    args = cli.parse_args()
    print(json.dumps(review(args.assignments, args.results), sort_keys=True, indent=2))
