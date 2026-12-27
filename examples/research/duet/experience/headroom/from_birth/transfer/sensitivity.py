"""Recompute both studies excluding only the key shared with the old fertility schedule."""
import argparse
from fractions import Fraction
from itertools import product
from math import comb
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[6]))
from examples.research.duet.experience.fertility import run as fertility
from examples.research.duet.experience.headroom.from_birth.transfer import crosscheck as raw
from examples.research.duet.experience.headroom.from_birth.transfer import comparisons as stats
from examples.research.duet.experience.headroom.from_birth.transfer import audit

OMIT = 3920000071
PAIRS = tuple(k for k in raw.PAIRS if k != OMIT)
PRICES = ("cheap", "standard")
EVENTS = ("intact", "specific")


def schedule():
    raw.check(set(raw.ALL).intersection(fertility.SEEDS) == {OMIT}, "fertility overlap")
    raw.check(raw.ALL[0] == raw.PAIRS[0] == OMIT and len(PAIRS) == 63, "exclusion")


def without(rows):
    raw.check(OMIT in rows, "missing assigned key")
    return {k: v for k, v in rows.items() if k != OMIT}


def raw_cases(directory):
    schedule()
    return {price: without(raw.window_table(directory/price, keys))
            for price, keys in zip(PRICES, (raw.ALL, raw.PAIRS), strict=True)}


def fraction(n, d):
    return Fraction(n, d) if d else ""


def errors(populations):
    for price, group in populations.items():
        rows = list(group.values())
        n = len(rows)
        raw.check(n == (255 if price == "cheap" else 63), "reduced size")
        for (rule, event), rates in raw.RATES.items():
            hits, false, misses, correct = [sum(r[rule] == flag and r[event] == actual for r in rows)
                                           for flag, actual in ((1, 1), (1, 0), (0, 1), (0, 0))]
            yield dict(price=price, rule=rule, outcome=event, n=n, hits=hits, false_alarms=false,
                       misses=misses, correct_negatives=correct, accuracy=Fraction(hits+correct, n),
                       sensitivity=fraction(hits, hits+misses), specificity=fraction(correct, correct+false),
                       rate_flagged=fraction(hits, hits+false), rate_unflagged=fraction(misses, misses+correct),
                       brier=sum((rates[r[rule]]-r[event])**2 for r in rows)/n,
                       constant_brier=sum((rates[2]-r[event])**2 for r in rows)/n)


def decision(p, direction, family):
    adjusted = min(1, family*p)
    return dict(p=p, numerator=p.numerator, denominator=p.denominator, adjusted=adjusted,
                passed=int(direction and adjusted < Fraction(1, 20)))


def fisher(scores):
    for row in scores:
        if row["price"] == "cheap" and row["rule"] == "response":
            h, f, m, c = [row[k] for k in ("hits", "false_alarms", "misses", "correct_negatives")]
            n, flags, events = h+f+m+c, h+f, h+m
            count = sum(comb(events, k)*comb(n-events, flags-k) for k in range(h, min(flags, events)+1))
            p = Fraction(count, comb(n, flags))
            raw.check(p == audit.previous.fisher(h, f, m, c), "independent Fisher probability")
            yield dict(outcome=row["outcome"], n=n, hits=h, false_alarms=f, misses=m, correct_negatives=c,
                       **decision(p, h*n > flags*events, 6))


def contrast(a, b, family):
    (w, l, t), p, diff = raw.signed(a, b)
    raw.check(p == stats.chance(w, l), "independent sign probability")
    return dict(n=len(a), wins=w, losses=l, ties=t, mean_difference=diff, **decision(p, w > l, family))


def paired(populations):
    for event in EVENTS:
        x, y = [[r[rule] == r[event] for r in populations["cheap"].values()] for rule in ("response", "depth")]
        yield dict(first="response", other="depth", metric=event+"_correct", **contrast(x, y, 6))
    for label, metric in (("depth", "depth_rate"), ("intact", "intact")):
        x, y = [[populations[p][k][metric] for k in PAIRS] for p in PRICES]
        yield dict(first="cheap", other="standard", metric=label, **contrast(x, y, 6))


def crossed(populations, directory):
    groups = {(p, p): data for p, data in populations.items()}
    for p in PRICES:
        other, = [v for v in PRICES if v != p]
        cases = without(raw.window_table(directory/p, raw.PAIRS))
        raw.check(tuple(cases) == PAIRS, "crossover exclusion")
        raw.check(all(cases[k]["prefix"] == populations[p][k]["prefix"] for k in PAIRS), "prefix mismatch")
        groups[p, other] = cases
    for varying, fixed, field in product(("development", "challenge"), PRICES, ("intact", "ticks")):
        x, y = [[groups[p, fixed][k][field] if varying == "development" else groups[fixed, p][k][field]
                 for k in PAIRS] for p in PRICES]
        yield dict(varying=varying, fixed_price=fixed, metric=field, **contrast(x, y, 8))


def build(out, source, switch=None):
    populations = raw_cases(source)
    out.mkdir()
    if switch:
        audit.a.write(out/"tests.csv", crossed(populations, switch))
    else:
        scores = list(errors(populations))
        audit.a.write(out/"scores.csv", scores)
        audit.a.write(out/"enrichment.csv", fisher(scores))
        audit.a.write(out/"paired.csv", paired(populations))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--main", type=Path, default=HERE/"data")
    cli.add_argument("--switch", type=Path, help="if provided, evaluate only the crossover contrasts")
    cli.add_argument("--out", type=Path, help="optional sensitivity output directory")
    cli.add_argument("--build", action="store_true", help="generate into an unused directory")
    args = cli.parse_args()
    target = args.out or (HERE/"switch" if args.switch else HERE)/"sensitivity"
    if args.build:
        build(target, args.main, args.switch)
    with tempfile.TemporaryDirectory() as work:
        fresh = Path(work)/"check"
        build(fresh, args.main, args.switch)
        audit.same(target, fresh)
    print("Verified sensitivity excluding exactly", OMIT)
    for path in sorted(target.glob("*.csv")):
        print(path.read_text().strip())
