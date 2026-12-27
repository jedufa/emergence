"""Audit the repeated diagonals, slot-level billing checks and switched challenge paths."""
import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import product
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[7]))
from examples.research.duet.experience.headroom.from_birth.transfer import audit as transfer, comparisons as stats
from examples.research.duet.experience.headroom.from_birth.transfer.switch import run

a, require = transfer.a, run.require
MAIN = HERE.parent/"data"
HEADER = (",".join(run.panel.run.HEADER)+"\n").encode()
FIRST = ["seed", "development_denom", "expected", "standard_actions", "cheap_actions",
         "standard_fee", "cheap_fee"]
DESIGNS = list(product(run.PRICES, repeat=2))
CODES = {k: "".join(v[0] for v in k) for k in DESIGNS}


def read_windows(directory, price, seeds):
    cases = {}
    for i in range(0, len(seeds), 32):
        path = directory/price/f"windows_{i//32}.csv"
        lines = path.read_bytes().splitlines(keepends=True)
        require(lines.pop(0) == HEADER and len(lines) == 40*len(seeds[i:i+32]), "window count")
        for j, seed in enumerate(seeds[i:i+32]):
            rows = lines[j*40:(j+1)*40]
            require(all(x.endswith(b"\n") for x in rows), "window terminator")
            a.validate(7, (seed, "move"), [x.decode("ascii").strip().split(",") for x in rows])
            cases[seed, price] = rows
    return cases


def baseline(directory):
    data = {}
    for price, seeds in run.panel.ARMS.items():
        data.update(read_windows(directory, price, seeds))
    return data


def first_step(line, seed, price, active):
    fields = line.decode("ascii").rstrip("\n").split(",")
    require(len(fields) == len(FIRST) and fields[:2] == [str(seed), str(run.PRICES[price])], "probe key")
    expected, high, low, paid_high, paid_low = fields[2:]
    require(len(expected) == len(paid_high) == len(paid_low) == 512, "probe length")
    require(expected == high == low and set(expected) <= set(".0123456"), "first action drift")
    require(512-expected.count(".") == active, "first census")
    for action, old, new in zip(expected, paid_high, paid_low, strict=True):
        allowed = {(".", ".")} if action == "." else {("0", "0"), ("1", "0"), ("1", "1")}
        require((old, new) in allowed, "fee nesting or coverage")
    return dict(zip(FIRST, fields, strict=True))


def parse(blob, seed, price, original):
    rows = blob.splitlines(keepends=True)
    require(len(rows) == 57 and all(x.endswith(b"\n") for x in rows), "raw case")
    same = rows[:24] + rows[25:41]
    require(same == original, f"same-price replay drift for {seed} {price}")
    active = int(rows[23].split(b",")[run.panel.run.HEADER.index("active")])
    probe = first_step(rows[24], seed, price, active)
    switched = rows[:24] + rows[41:]
    receipt = dict(seed=seed, development=price, active=active, standard_charged=probe["standard_fee"].count("1"),
                   cheap_charged=probe["cheap_fee"].count("1"), raw_sha256=sha256(blob).hexdigest(),
                   matched_sha256=sha256(HEADER+b"".join(same)).hexdigest(),
                   switched_sha256=sha256(HEADER+b"".join(switched)).hexdigest())
    return switched, probe, receipt


def metric_cases(rows, seed):
    data = a.validate(7, (seed, "move"), [x.decode("ascii").strip().split(",") for x in rows])
    hard = [data["hard", i] for i in range(1, 5)]
    live = {k: data[k, 4]["active"] for k in ("hard", "recent", "target", "older")}
    return dict(**live, intact=int(live["hard"] > 0),
                specific=int(bool(live["hard"] and live["recent"] and live["older"] and not live["target"])),
                **{k: sum(w[k] for w in hard) for k in ("ticks", "decisions", "births", "exposure", "actual")})


def summary(data):
    for dev, shock in DESIGNS:
        rows = [data[k, dev, shock] for k in run.SEEDS]
        yield dict(development=dev, challenge=shock, n=len(rows),
                   **{key: sum(r[key] > 0 for r in rows) for key in ("intact", "recent", "target", "older", "specific")},
                   **{key: sum(r[key] for r in rows) for key in ("ticks", "decisions", "births", "exposure", "actual")})


def comparisons():
    for varying, fixed, metric in product(("development", "challenge"), run.PRICES, ("intact", "ticks")):
        pair = [(p, fixed) if varying == "development" else (fixed, p) for p in ("cheap", "standard")]
        yield varying, fixed, metric, pair


def differences(data):
    for seed in run.SEEDS:
        row = dict(seed=seed)
        for k in DESIGNS:
            row[CODES[k]+"_active"] = data[(seed, *k)]["hard"]
            row[CODES[k]+"_ticks"] = data[(seed, *k)]["ticks"]
        for varying, fixed, metric, pair in comparisons():
            x, y = [data[(seed, *k)][metric] for k in pair]
            row[f"{varying}_{fixed}_{metric}"] = x-y
        yield row


def paired(rows):
    for varying, fixed, metric, _ in comparisons():
        diff = [r[f"{varying}_{fixed}_{metric}"] for r in rows]
        w, l = sum(x > 0 for x in diff), sum(x < 0 for x in diff)
        p = stats.chance(w, l)
        adjusted = min(Fraction(1), 8*p)
        yield dict(varying=varying, fixed_price=fixed, metric=metric, n=len(rows), wins=w, losses=l,
                   ties=len(rows)-w-l, mean_difference=Fraction(sum(diff), len(rows)), p=p,
                   numerator=p.numerator, denominator=p.denominator, adjusted=adjusted,
                   passed=int(adjusted < Fraction(1, 20) and w > l))


def patterns(data):
    histories = [tuple(data[(seed, *k)]["intact"] for k in DESIGNS) for seed in run.SEEDS]
    for pattern in product((0, 1), repeat=4):
        yield dict(zip(CODES.values(), pattern, strict=True), origins=histories.count(pattern))


def build(out, raw, main=MAIN):
    require({x.name for x in raw.iterdir()} == {run.name(*k) for k in run.CASES}, "case list")
    out.mkdir()
    original = baseline(main)
    switched, data, probes, receipts = {}, {}, [], []
    for seed, price in run.CASES:
        case = (seed, price)
        blob = (raw/run.name(*case)).read_bytes()
        new, probe, receipt = parse(blob, seed, price, original[case])
        probes.append(probe)
        receipts.append(receipt)
        switched[case] = new
        other = "standard" if price == "cheap" else "cheap"
        data[seed, price, price] = metric_cases(original[case], seed)
        data[seed, price, other] = metric_cases(new, seed)
    for price in run.PRICES:
        (out/price).mkdir()
        for i in range(0, len(run.SEEDS), 32):
            rows = (b"".join(switched[k, price]) for k in run.SEEDS[i:i+32])
            (out/price/f"windows_{i//32}.csv").write_bytes(HEADER+b"".join(rows))
    a.write(out/"first.csv", probes)
    a.write(out/"replays.csv", receipts)
    a.write(out/"summary.csv", summary(data))
    pairs = list(differences(data))
    a.write(out/"pairs.csv", pairs)
    a.write(out/"patterns.csv", patterns(data))
    a.write(out/"tests.csv", paired(pairs))


def reconstruct(out, main, root):
    root.mkdir()
    original = baseline(main)
    crossed = {}
    for price in run.PRICES:
        crossed.update(read_windows(out, price, run.SEEDS))
    lines = (out/"first.csv").read_bytes().splitlines(keepends=True)
    require(lines.pop(0) == (",".join(FIRST)+"\n").encode(), "first header")
    for case, probe in zip(run.CASES, lines, strict=True):
        same, new = original[case], crossed[case]
        require(same[:24] == new[:24], "changed prefix")
        (root/run.name(*case)).write_bytes(b"".join(same[:24]+[probe]+same[24:]+new[24:]))


def verify(out, raw=None, main=MAIN, *, verbose=True):
    with tempfile.TemporaryDirectory() as work:
        temp = Path(work)
        reconstruct(out, main, temp/"copy")
        if raw:
            transfer.same(temp/"copy", raw)
        build(temp/"new", temp/"copy", main)
        transfer.same(temp/"new", out)
    if not verbose:
        return
    print("Verified", len(run.CASES), "paired developments, repeated challenges and first actions.")
    print((out/"summary.csv").read_text().strip())
    print((out/"tests.csv").read_text().strip())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path, nargs="?", default=HERE/"data")
    cli.add_argument("--main", type=Path, default=MAIN, help="first transfer's data directory")
    cli.add_argument("--raw", type=Path, help="regenerated switch experiment")
    cli.add_argument("--build", action="store_true", help="generate into an unused output path")
    args = cli.parse_args()
    if args.build:
        require(args.raw is not None, "provide --raw to build")
        build(args.out, args.raw, args.main)
    verify(args.out, args.raw, args.main)
