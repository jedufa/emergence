"""Masked counterfactual evaluation on a completed prospect.panel grid."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

from prospect import policy as v1
from .policy import NAMES, PAIR_LIMIT, WORST, allowance, schedule

HERE = Path(__file__).resolve().parent
SURVEY = "seed living carriers end restricted forecast behavioral challenge_ticks challenge_decisions".split()
PAIR = "seed field intact restricted ticks decisions altered".split()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_pair(ticks, decisions, a, b):
    check(0 <= a <= 512 and 0 <= b <= 512, "Invalid final population")
    check(2 + 14399 * (bool(a) + bool(b)) <= ticks <= WORST, "Impossible paired tick cost")
    check(ticks <= decisions <= 512 * ticks, "Impossible decision count")


def read_panel(folder):
    # The evaluator has the grid. The policy receives a narrow survey projection only.
    with (folder / "selected.csv").open(newline="") as src:
        cohort = {}
        for r in csv.DictReader(src):
            x = {name: int(r[name]) for name in SURVEY}
            x["selection"] = r["selection"]
            s = x["seed"]
            check(s not in cohort and 0 < s < 2**32, "Invalid or duplicate origin")
            check(0 < x["living"] <= 512 and 0 <= x["carriers"] <= x["living"] and
                  x["forecast"] == (3*x["carriers"] >= x["living"]) and
                  x["behavioral"] in (0, 1), "Invalid original forecast")
            check_pair(x["challenge_ticks"], x["challenge_decisions"], x["end"], x["restricted"])
            cohort[s] = x
    pairs = {}
    with (folder / "pairs.csv").open(newline="") as src:
        rows = csv.DictReader(src)
        check(rows.fieldnames == PAIR, "Wrong pair columns")
        for r in rows:
            check(None not in r, "Extra pair values")
            p = {name: int(r[name]) for name in PAIR}
            key = p["seed"], p["field"]
            check(key not in pairs and key[0] in cohort and 0 < key[1] < 2**32, "Unexpected pair")
            check_pair(p["ticks"], p["decisions"], p["intact"], p["restricted"])
            check(0 <= p["altered"] <= p["decisions"], "Impossible intervention count")
            pairs[key] = p
    fields = tuple(sorted({field for _, field in pairs}))
    check(len(cohort) == 16 and len(fields) == 8 and len(pairs) == 128 and
          not set(fields).intersection(cohort), "Expected complete 16 by 8 panel")
    return cohort, fields, pairs


def replay(name, cohort, fields, purchase, cap):
    """Call purchase(seed, field) only after reserving the worst possible tick cost."""
    machine = schedule(name, cohort, fields)
    left = cap
    answer = None
    trace = []
    observed = {s: [] for s in cohort}
    queried = set()
    while len(trace) < PAIR_LIMIT and left >= WORST:
        s, f, reason = machine.send(answer)
        check(s in cohort and f in fields and (s, f) not in queried, "Invalid or repeated request")
        queried.add((s, f))
        left -= WORST
        record = dict(purchase(s, f))
        check(record.keys() == set(PAIR) and (record["seed"], record["field"]) == (s, f),
              "Wrong pair returned")
        check_pair(record["ticks"], record["decisions"], record["intact"], record["restricted"])
        left += WORST - record["ticks"]
        trace.append(dict(**record, reason=reason, remaining=left))
        observed[s].append(record)
        answer = record.copy()
    machine.close()
    stats = {"pairs": 0, "ticks": 0, "decisions": 0, **v1.score(cohort, observed)}
    check(cap - left == stats["ticks"] and left >= 0, "Tick mismatch")
    return dict(cap=cap, unspent=left, metrics=stats, trace=trace,
                outcomes={str(s): v1.find(x, observed[s]) for s, x in cohort.items()})


def positives(outcomes, event):
    return sorted(int(s) for s, record in outcomes.items() if record[event])


def compare(folder):
    cohort, fields, answers = read_panel(folder)
    caps = {"tick_cap": allowance(cohort), "pairs_32": PAIR_LIMIT * WORST}
    trials = {}
    # Only the broker has access to the grid. Do not pass reference scores to policies.
    for offset in range(8):
        order = fields[offset:] + fields[:offset]
        trials[offset] = {
            label: {name: replay(name, cohort, order, lambda s, f: answers[s, f], cap)
                    for name in NAMES}
            for label, cap in caps.items()}
    full = {s: [answers[s, f] for f in fields] for s in cohort}
    truth = {str(s): v1.find(cohort[s], full[s]) for s in cohort}
    benchmark = json.loads((folder / "comparison.json").read_text())
    check(v1.compare(cohort, fields, answers) == benchmark, "Panel baseline mismatch")
    primary = trials[0]
    for name, old in (("fixed_two", "fixed"), ("v1", "adaptive")):
        check(primary["pairs_32"][name]["metrics"] == benchmark[old], "Baseline replay failed")
    for policies in primary.values():
        for result in policies.values():
            events = {}
            for event in v1.EVENTS:
                found = positives(result["outcomes"], event)
                all_positive = positives(truth, event)
                check(set(found) <= set(all_positive), "Invalid detection")
                events[event] = dict(found=found, missed=sorted(set(all_positive)-set(found)),
                                     denominator=len(all_positive))
            result["events"] = events
    rotations = {label: {name: [trials[i][label][name]["metrics"] for i in range(8)]
                         for name in NAMES} for label in caps}
    return dict(fields=fields, budgets=caps, selected=list(cohort), primary=primary,
                full=dict(metrics=v1.score(cohort, full), outcomes=truth), rotations=rotations,
                code={p.name: sha(p) for p in (HERE/"PROTOCOL.md", HERE/"policy.py", HERE/"replay.py")},
                original_policy=sha(Path(v1.__file__)),
                inputs={p: sha(folder/p) for p in ("selected.csv", "pairs.csv", "comparison.json")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    outputs = parser.add_mutually_exclusive_group()
    outputs.add_argument("--save", type=Path, help="Create a new JSON result")
    outputs.add_argument("--audit", type=Path, help="Read-only replay and exact result check")
    args = parser.parse_args()
    report = compare(args.panel)
    raw = (json.dumps(report, sort_keys=True, indent=2) + "\n").encode()
    if args.save:
        with args.save.open("xb") as f:
            f.write(raw)
    if args.audit:
        check(args.audit.read_bytes() == raw, "Saved result changed")
    print("budget policy pairs ticks decisions", *v1.EVENTS)
    for budget, policies in report["primary"].items():
        for policy, r in policies.items():
            stats = r["metrics"]
            print(budget, policy, *(stats[k] for k in ("pairs", "ticks", "decisions", *v1.EVENTS)))
    print("full reference", report["full"]["metrics"])


if __name__ == "__main__":
    main()
