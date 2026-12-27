"""Independent raw-window check. Uses no study functions or simulation code."""
import argparse
import csv
from fractions import Fraction as Q
from hashlib import sha256
from math import comb
from pathlib import Path


HERE = Path(__file__).resolve().parent
ALL = tuple(3920000071 + 19763*i for i in range(256))
PAIRS = ALL[::4]
RATES = {
    # Old unflagged, flagged and population-wide success rates.
    ("response", "intact"): (Q(0), Q(14, 17), Q(14, 256)),
    ("response", "specific"): (Q(0), Q(12, 17), Q(12, 256)),
    ("depth", "intact"): (Q(1, 241), Q(13, 15), Q(14, 256)),
    ("depth", "specific"): (Q(1, 241), Q(11, 15), Q(12, 256)),
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def table(file):
    with file.open(newline="") as src:
        return list(csv.DictReader(src))


def close(value, known):
    check(value == f"{float(known):.12g}", "numeric discrepancy")


def signed(xs, ys):
    differences = [a-b for a, b in zip(xs, ys, strict=True)]
    w = sum(a > 0 for a in differences)
    l = sum(a < 0 for a in differences)
    n = w+l
    # Sum all equally or more imbalanced assignments, including the observed tails.
    ways = sum(comb(n, i) for i in range(n+1) if abs(n-2*i) >= abs(w-l))
    return (w, l, len(xs)-n), Q(ways, 2**n), Q(sum(differences), len(xs))


def check_test(row, p, positive, family):
    check(Q(int(row["numerator"]), int(row["denominator"])) == p, "exact probability")
    close(row["p"], p)
    close(row["adjusted"], min(1, family*p))
    check(int(row["passed"]) == (positive and 20*family*p < 1), "adjusted decision")


def check_pair(row, x, y, family):
    counts, p, difference = signed(x, y)
    check(int(row["n"]) == len(x), "paired size")
    check(tuple(int(row[k]) for k in ("wins", "losses", "ties")) == counts, "paired counts")
    close(row["mean_difference"], difference)
    check_test(row, p, counts[0] > counts[1], family)


def window_table(base, keys):
    result = {}
    for i in range(0, len(keys), 32):
        file = base/f"windows_{i//32}.csv"
        raw = file.read_bytes().splitlines(keepends=True)
        rows = table(file)
        check(len(rows) == 1280, "window count")
        for j, seed in enumerate(keys[i:i+32]):
            item = rows[j*40:(j+1)*40]
            check({int(r["seed"]) for r in item} == {seed}, "key order")
            check([r["phase"] for r in item] == ["source"]*24 + ["recent"]*4 + ["target"]*4 +
                  ["older"]*4 + ["hard"]*4, "branch order")
            def total(key):
                return sum(int(r[key]) for r in item[21:24])
            def active(i):
                return int(item[i]["active"])
            depth = Q(int(item[23]["deep"]), active(23) or 1)
            response = Q(total("favors")-total("avoids"), total("probes") or 1)
            prefix = raw[0] + b"".join(raw[1+j*40:25+j*40])
            result[seed] = dict(depth_rate=depth, response_rate=response, depth=depth >= Q(1, 3),
                                response=response >= Q(3, 200), prefix=sha256(prefix).hexdigest(),
                                intact=active(39) > 0,
                                specific=bool(active(39) and active(27) and active(35) and not active(31)),
                                ticks=sum(int(r["ticks"]) for r in item[36:]))
    return result


def compare_predictions(base, sealed):
    populations = {"cheap": window_table(base/"cheap", ALL), "standard": window_table(base/"standard", PAIRS)}
    flags = table(sealed)
    check([(r["price"], int(r["seed"])) for r in flags] ==
          [(price, seed) for price in populations for seed in populations[price]], "prediction inventory")
    for r in flags:
        item = populations[r["price"]][int(r["seed"])]
        check(item["prefix"] == r["development_sha256"], "development digest")
        check(item["response"] == int(r["predict"]) and item["depth"] == int(r["depth_predict"]), "flag")
        close(r["response"], item["response_rate"])
    score_rows = table(base/"scores.csv")
    cal = table(base/"calibration.csv")
    tests = table(base/"enrichment.csv")
    check((len(score_rows), len(cal), len(tests)) == (8, 16, 2), "result inventory")
    for row in score_rows:
        price, rule, event = row["price"], row["rule"], row["outcome"]
        ps = RATES[rule, event]
        sample = list(populations[price].values())
        n = len(sample)
        for flag in (0, 1):
            selected = [r for r in sample if r[rule] == flag]
            events = sum(r[event] for r in selected)
            only, = [b for b in cal if (b["price"], b["rule"], b["outcome"], int(b["flag"])) ==
                     (price, rule, event, flag)]
            close(only["forecast"], ps[flag])
            check((int(only["n"]), int(only["events"])) == (len(selected), events), "calibration bin")
            if selected:
                close(only["observed"], Q(events, len(selected)))
                close(only["gap"], Q(events, len(selected))-ps[flag])
            else:
                check(only["observed"] == only["gap"] == "", "empty bin")
        close(row["brier"], sum((ps[r[rule]]-r[event])**2 for r in sample)/n)
        close(row["constant_brier"], sum((ps[2]-r[event])**2 for r in sample)/n)
        correct = sum(r[rule] == r[event] for r in sample)
        close(row["accuracy"], Q(correct, n))
        k, events = sum(r[rule] for r in sample), sum(r[event] for r in sample)
        hits = sum(r[event] and r[rule] for r in sample)
        fields = ("hits", "false_alarms", "misses", "correct_negatives")
        check(tuple(int(row[k]) for k in fields) == (hits, k-hits, events-hits, correct-hits), "errors")
        if price == "cheap" and rule == "response":
            # Hold outcomes fixed and count flag placements instead of survivor placements.
            ways = sum(comb(events, j)*comb(n-events, k-j) for j in range(hits, min(k, events)+1))
            test, = [b for b in tests if b["outcome"] == event]
            check_test(test, Q(ways, comb(n, k)), n*hits > k*events, 6)
    paired = table(base/"paired.csv")
    check(len(paired) == 4, "paired panel length")
    for row in paired:
        key = row["metric"]
        if key.endswith("_correct"):
            event = key.split("_")[0]
            x = [r["response"] == r[event] for r in populations["cheap"].values()]
            y = [r["depth"] == r[event] for r in populations["cheap"].values()]
        else:
            field = "depth_rate" if key == "depth" else "intact"
            x, y = [[populations[p][k][field] for k in PAIRS] for p in ("cheap", "standard")]
        check_pair(row, x, y, 6)
    print("Independently verified 320 forecasts, calibration, errors and six tests.")
    return populations


def compare_switch(populations, base):
    arms = tuple(populations)
    cases = {(p, p): data for p, data in populations.items()}
    for p in arms:
        other, = [q for q in arms if q != p]
        cases[p, other] = window_table(base/p, PAIRS)
        for key in PAIRS:
            check(cases[p, other][key]["prefix"] == populations[p][key]["prefix"], "changed prefix")
    tests = table(base/"tests.csv")
    check(len(tests) == 8, "switch tests")
    for row in tests:
        field, fixed = row["metric"], row["fixed_price"]
        x, y = [[cases[p, fixed][k][field] if row["varying"] == "development" else cases[fixed, p][k][field]
                 for k in PAIRS] for p in arms]
        check_pair(row, x, y, 8)
    print("Independently verified eight price timing contrasts across 64 pairs.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=HERE/"data")
    cli.add_argument("--flags", type=Path, default=HERE/"predictions.csv")
    cli.add_argument("--switch", type=Path, help="optionally include crossover tables")
    args = cli.parse_args()
    sample = compare_predictions(args.data, args.flags)
    if args.switch:
        compare_switch(sample, args.switch)
