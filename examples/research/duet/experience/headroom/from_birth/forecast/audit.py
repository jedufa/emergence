"""Reproduce the 256 forecasts, check all windows, then test enrichment."""
import argparse
from fractions import Fraction
from math import comb
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[6]))
from examples.research.duet.experience.headroom.from_birth.forecast import panel as p, predict

a, require = predict.a, p.require
OUTCOMES = ("intact", "specific")
CHUNKS = [p.CASES[i:i+32] for i in range(0, 256, 32)]


def fisher(hits, alarms, misses, correct):
    """Probability of this many or more hits given both margins."""
    require(min(hits, alarms, misses, correct) >= 0, "negative cell")
    flagged = hits + alarms
    events = hits + misses
    n = flagged + misses + correct
    upper = min(events, flagged)
    ways = sum(comb(flagged, i)*comb(n-flagged, events-i) for i in range(hits, upper+1))
    return Fraction(ways, comb(n, events))


def classify(flag, event):
    return (("correct_negative", "miss"), ("false_alarm", "hit"))[flag][event]


def endpoints(hard, recent, target, older):
    return dict(intact=int(bool(hard)), specific=int(bool(hard and recent and older and not target)))


def record(row, data):
    seed = row["seed"]
    source = data[seed, "move", "source"]
    require(all(row[k] == source[k] for k in ("active", "deep", "favors", "avoids", "probes", "response")),
            "forecast disagrees with full observations")
    live = {k: data[seed, "move", k]["active"] for k in ("hard", "recent", "target", "older")}
    actual = endpoints(**live)
    results = dict(seed=seed, **live, **actual)
    for name in OUTCOMES:
        results["response_"+name] = classify(row["predict"], actual[name])
        results["depth_"+name] = classify(row["depth_predict"], actual[name])
    return results


def statistics(results, rule):
    for outcome in OUTCOMES:
        values = [r[rule+"_"+outcome] for r in results]
        h, f, m, c = (values.count(label) for label in ("hit", "false_alarm", "miss", "correct_negative"))
        require(h+f+m+c == len(results), "unclassified case")
        row = dict(rule=rule, outcome=outcome, hits=h, false_alarms=f, misses=m, correct_negatives=c,
                   rate_flagged=Fraction(h, h+f) if h+f else "",
                   rate_unflagged=Fraction(m, m+c) if m+c else "")
        if rule == "response":
            q = fisher(h, f, m, c)
            adj = min(Fraction(1), len(OUTCOMES)*q)
            row.update(p=q, numerator=q.numerator, denominator=q.denominator, adjusted=adj,
                       passed=int(adj < Fraction(1, 20) and h*c > f*m))
        yield row


def inventory(root):
    for sub, cases in (("main", p.CASES), ("alternate", p.CONTROLS)):
        require({f.name for f in (root/sub).glob("*.csv")} == set(map(p.repeat.labels, cases)),
                "case inventory "+sub)


def build(out, raw, frozen):
    inventory(raw)
    main, alt = raw/"main", raw/"alternate"
    out.mkdir()
    flags = predict.compute(main, out/"predictions.csv")
    require((out/"predictions.csv").read_bytes() == frozen.read_bytes(), "changed forecast")
    for case in p.CONTROLS:
        name = p.repeat.labels(case)
        require((main/name).read_bytes() == (alt/name).read_bytes(), "alternate replay "+name)
    for i, group in enumerate(CHUNKS):
        (out/f"windows_{i}.csv").write_bytes(p.repeat.merge(main/p.repeat.labels(k) for k in group))
    (out/"controls.csv").write_bytes(p.repeat.merge(alt/p.repeat.labels(k) for k in p.CONTROLS))
    a.write(out/"origins.csv", (x for k in p.CASES for x in a.reduce_case(7, k, main/p.repeat.labels(k))))
    # Restrict the historical table validator to this study's single arm.
    with patch.object(p.run, "ARMS", ("move",)):
        data = a.read(7, out/"origins.csv", p.SEEDS)
        a.write(out/"summary.csv", a.summary(data, p.SEEDS))
    results = [record(r, data) for r in flags]
    a.write(out/"outcomes.csv", results)
    a.write(out/"tests.csv", statistics(results, "response"))
    a.write(out/"benchmark.csv", statistics(results, "depth"))


def verify(out, raw=None):
    if raw:
        inventory(raw)
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        for sub in ("main", "alternate"):
            (root/sub).mkdir()
        for i, group in enumerate(CHUNKS):
            p.repeat.split((out/f"windows_{i}.csv").read_bytes(), group, root/"main")
        p.repeat.split((out/"controls.csv").read_bytes(), p.CONTROLS, root/"alternate")
        if raw:
            for sub in ("main", "alternate"):
                for file in (root/sub).iterdir():
                    require(file.read_bytes() == (raw/sub/file.name).read_bytes(), "raw mismatch "+file.name)
        fresh = root/"fresh"
        build(fresh, root, out/"predictions.csv")
        require({f.name for f in fresh.iterdir()} == {f.name for f in out.iterdir()}, "evidence inventory")
        for file in fresh.iterdir():
            require(file.read_bytes() == (out/file.name).read_bytes(), "changed "+file.name)
    print("Verified 256 origins and four control replays")
    print((out/"tests.csv").read_text().strip())
    print((out/"benchmark.csv").read_text().strip())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path, nargs="?", default=HERE/"data")
    cli.add_argument("--archive", type=Path, help="earlier How Memory Evolved evidence ZIP")
    cli.add_argument("--raw", type=Path, help="compare against a regenerated panel")
    cli.add_argument("--predictions", type=Path, help="build a new output from raw files and earlier predictions")
    args = cli.parse_args()
    p.check_keys(args.archive)
    if args.predictions:
        require(args.raw is not None, "provide --raw to build")
        build(args.out, args.raw, args.predictions)
    verify(args.out, args.raw)
