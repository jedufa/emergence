"""Prespecified transport comparisons and calibration using the old sample's fixed probabilities."""
import csv
from fractions import Fraction
from hashlib import sha256
from math import comb

from examples.research.duet.experience.headroom.from_birth.forecast import audit as previous
from examples.research.duet.experience.headroom.from_birth.transfer import panel

require = panel.require
OUTCOMES = previous.OUTCOMES
RULES = {"response": "predict", "depth": "depth_predict"}
FAMILY = 6
PRIOR = {
    "predictions": "1d6d81939c8495ee3e8da152104c3694b67e547549219bda120d241ecd9565e4",
    "outcomes": "47c614639c6364135207626ffc77d7b9cfe3aa21a47eb97b5f8d400f5b0109de",
}


def historical_rates():
    """Only the fixed earlier panel supplies probabilities, even for empty new bins."""
    tables = {}
    for stem, expected in PRIOR.items():
        path = panel.previous.HERE/"data"/(stem + ".csv")
        require(sha256(path.read_bytes()).hexdigest() == expected, "changed earlier panel")
        with path.open(newline="") as src:
            tables[stem] = list(csv.DictReader(src))
        require([int(r["seed"]) for r in tables[stem]] == panel.previous.SEEDS, "earlier key order")
    return {(rule, event, flag): [int(y[event]) for x, y in zip(tables["predictions"], tables["outcomes"],
                                                               strict=True) if int(x[code]) == flag]
            for rule, code in RULES.items() for event in OUTCOMES for flag in (0, 1)}


def chance(wins, losses):
    require(min(wins, losses) >= 0, "negative counts")
    n = wins + losses
    tail = sum(comb(n, k) for k in range(min(wins, losses)+1))
    return min(Fraction(1), Fraction(2*tail, 2**n))


def decision(p, direction):
    adjusted = min(Fraction(1), FAMILY*p)
    return dict(p=p, numerator=p.numerator, denominator=p.denominator,
                adjusted=adjusted, passed=int(direction and adjusted < Fraction(1, 20)))


def sign_test(first, other, metric, pairs):
    wins = sum(x > y for x, y in pairs)
    losses = sum(x < y for x, y in pairs)
    diff = sum(x-y for x, y in pairs)
    return dict(first=first, other=other, metric=metric, n=len(pairs), wins=wins, losses=losses,
                ties=len(pairs)-wins-losses, mean_difference=Fraction(diff, len(pairs)),
                **decision(chance(wins, losses), wins > losses))


def fraction(num, denom):
    return Fraction(num, denom) if denom else ""


def group_rates(old, new):
    require(old, "empty historical bin")
    n, m = len(old), len(new)
    p = Fraction(sum(old), n)
    return dict(historical_n=n, historical_events=sum(old), forecast=p, n=m, events=sum(new),
                observed=fraction(sum(new), m), gap=Fraction(sum(new), m)-p if m else "")


def calibration(rows, old):
    for price in panel.ARMS:
        subset = [r for r in rows if r["price"] == price]
        for rule, code in RULES.items():
            for event in OUTCOMES:
                for flag in (0, 1):
                    outcomes = [r[event] for r in subset if r[code] == flag]
                    yield dict(price=price, rule=rule, outcome=event, flag=flag,
                               **group_rates(old[rule, event, flag], outcomes))


def scores(cal):
    for price, seeds in panel.ARMS.items():
        for rule in RULES:
            for event in OUTCOMES:
                off, on = [r for r in cal if (r["price"], r["rule"], r["outcome"]) == (price, rule, event)]
                n = len(seeds)
                require(off["flag"] == 0 and on["flag"] == 1 and off["n"]+on["n"] == n, "bad bins")
                h, f = on["events"], on["n"]-on["events"]
                m, c = off["events"], off["n"]-off["events"]
                pos, neg = on["forecast"], off["forecast"]
                ref = Fraction(on["historical_events"]+off["historical_events"],
                               on["historical_n"]+off["historical_n"])
                brier = (h*(1-pos)**2 + f*pos**2 + m*(1-neg)**2 + c*neg**2)/n
                baseline = ((h+m)*(1-ref)**2 + (f+c)*ref**2)/n
                yield dict(price=price, rule=rule, outcome=event, n=n, hits=h, false_alarms=f,
                           misses=m, correct_negatives=c, accuracy=Fraction(h+c, n),
                           sensitivity=fraction(h, h+m), specificity=fraction(c, c+f),
                           brier=brier, constant_rate=ref, constant_brier=baseline)


def enrichment(score_rows):
    for r in score_rows:
        if (r["price"], r["rule"]) == ("cheap", "response"):
            h, f, m, c = (r[name] for name in ("hits", "false_alarms", "misses", "correct_negatives"))
            yield dict(outcome=r["outcome"], hits=h, false_alarms=f, misses=m, correct_negatives=c,
                       **decision(previous.fisher(h, f, m, c), h*c > f*m))


def paired(rows):
    cheap = {x["seed"]: x for x in rows if x["price"] == "cheap"}
    standard = {x["seed"]: x for x in rows if x["price"] == "standard"}
    require(list(cheap) == panel.SEEDS and list(standard) == panel.ARMS["standard"], "unpaired keys")
    for event in OUTCOMES:
        pairs = [(int(r["predict"] == r[event]), int(r["depth_predict"] == r[event])) for r in cheap.values()]
        yield sign_test("response", "depth", event+"_correct", pairs)
    for metric in ("depth", "intact"):
        pairs = [(cheap[k][metric], standard[k][metric]) for k in standard]
        yield sign_test("cheap", "standard", metric, pairs)
