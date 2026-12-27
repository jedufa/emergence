"""Fresh masked origins for the prospective duration and prediction tests."""
import argparse
from fractions import Fraction
import json
from math import comb, sqrt
from pathlib import Path
import random
from statistics import mean, median
import sys

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[4]))
from examples.research.duet.experience.aperiodic import study

CASES = [(3940000019+10009*i, "masked") for i in range(40)]
ARMS = ("hard", *study.EXTRA["masked"])
FAMILY = 8


def ranks(values):
    # Twice the centered midrank. Integer ties are exact, even on shuffles.
    return [sum((v > u)-(v < u) for u in values) for v in values]


def correlation(x, y, test=False):
    a, b = ranks(x), ranks(y)
    scale = sqrt(sum(i*i for i in a)*sum(j*j for j in b))
    if not scale:
        return None, 1.

    def product(row):
        return sum(i*j for i, j in zip(row, b, strict=True))
    observed = product(a)
    if not test:
        return observed/scale, None
    rng = random.Random(2701217)
    count = 1
    for _ in range(19999):
        trial = a.copy()
        rng.shuffle(trial)
        count += abs(product(trial)) >= abs(observed)
    return observed/scale, count/20000


def fisher(flags, survived):
    n, m, k = len(flags), sum(flags), sum(survived)
    hit = sum(x*y for x, y in zip(flags, survived, strict=True))

    def weight(value):
        return comb(m, value)*comb(n-m, k-value)

    observed = weight(hit)
    tail = sum(weight(i) for i in range(max(0, m+k-n), min(m, k)+1) if weight(i) <= observed)
    return dict(flagged=m, flagged_success=hit, other=n-m, other_success=k-hit,
                p=tail/comb(n, k))


def paired(values):
    wins, losses = sum(v > 0 for v in values), sum(v < 0 for v in values)
    return dict(wins=wins, losses=losses, ties=len(values)-wins-losses,
                mean=mean(values), median=median(values), p=study.exact(wins, losses))


def predictors(panel):
    last = panel["source", 24]

    def total(k):
        return sum(panel["source", i][k] for i in (22, 23, 24))

    decisions, alive = total("decisions") or 1, last["active"] or 1
    return dict(
        response=Fraction(total("favors")-total("avoids"), total("probes") or 1),
        births=total("births"), breeders=total("breeders"),
        net_food_per_decision=Fraction(total("earned")-total("lost"), decisions),
        births_per_decision=Fraction(total("births"), decisions),
        breeders_per_decision=Fraction(total("breeders"), decisions),
        alive=last["active"], width=Fraction(last["power"], alive),
        depth3=Fraction(last["deep"], alive))


def summarize(path):
    panels = [p for _, p in study.decode(path, CASES)]
    tests, summaries = {}, {}
    durations = {name: [sum(p[name, i]["ticks"] for i in range(1, 5))
                        for p in panels] for name in ARMS}
    living = {name: [int(p[name, 4]["active"] > 0) for p in panels] for name in ARMS}
    for name in ARMS:
        summaries[name] = dict(mean=mean(durations[name]), median=median(durations[name]),
                               survived=sum(living[name]))
    for a, b in [("hard", "short"), ("hard", "zero"), ("hard", "third"), ("fourth", "third")]:
        values = [x-y for x, y in zip(durations[a], durations[b])]
        tests[a+"_"+b] = dict(**paired(values), wins240=sum(v >= 240 for v in values),
                              losses240=sum(v <= -240 for v in values))
    tests["margin"] = paired([x-y-240 for x, y in zip(durations["hard"], durations["third"])])
    tests["survival"] = paired([x-y for x, y in zip(living["hard"], living["third"])])
    measures = [predictors(p) for p in panels]
    flags = [m["response"] >= Fraction(1, 4) for m in measures]
    tests["flag"] = fisher(flags, living["hard"])
    scores = {}
    for key in measures[0]:
        rho, p = correlation([m[key] for m in measures], durations["hard"], key == "response")
        scores[key] = rho
        if key == "response":
            tests["prediction"] = dict(rho=rho, p=p)
    if len(tests) != FAMILY:
        raise ValueError("unexpected test family")
    for record in tests.values():
        record["adjusted"] = min(1., record["p"]*FAMILY)
    return dict(origins=len(panels),
                living_sources=sum(bool(m["alive"]) for m in measures),
                response=float(mean(m["response"] for m in measures)),
                missing_probes=sum(not any(p["source", i]["probes"] for i in (22, 23, 24))
                                   for p in panels),
                arms=summaries, tests=tests, correlations=scores)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--jobs", type=int, default=2, choices=range(1, 17))
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true")
    group.add_argument("--one", type=int, choices=range(len(CASES)), metavar="INDEX")
    args = cli.parse_args()
    if args.one is not None:
        study.run(args.output, [CASES[args.one]], solo=True)
    else:
        if not args.check:
            study.run(args.output, CASES, jobs=args.jobs)
        print(json.dumps(summarize(args.output), indent=2))
