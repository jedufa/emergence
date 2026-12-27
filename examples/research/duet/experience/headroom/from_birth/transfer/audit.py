"""Recompute the sealed forecasts, price contrasts, calibration and all retained observations."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[6]))
from examples.research.duet.experience.headroom.from_birth.transfer import panel, forecast, comparisons as stats
from examples.research.duet.experience.headroom.from_birth.forecast import audit as previous

a, require = previous.a, panel.require
repeat = panel.previous.repeat
FLAGS = HERE/"predictions.csv"


def groups(price):
    keys = panel.cases(panel.ARMS[price])
    for i in range(0, len(keys), 32):
        yield f"windows_{i//32}.csv", keys[i:i+32]
    yield "controls.csv", panel.cases(panel.CONTROLS)


def subdir(name):
    return "alternate" if name == "controls.csv" else "main"


def inventory(raw):
    require({x.name for x in raw.iterdir()} == set(panel.ARMS), "raw price inventory")
    for price, seeds in panel.ARMS.items():
        root = raw/price
        require({x.name for x in root.iterdir()} == {"main", "alternate"}, "stage inventory")
        for stage, members in (("main", seeds), ("alternate", panel.CONTROLS)):
            require({x.name for x in (root/stage).iterdir()} == set(map(panel.labels, panel.cases(members))),
                    "case inventory")


def read_price(out, raw, price):
    seeds = panel.ARMS[price]
    main = raw/price/"main"
    dest = out/price
    dest.mkdir()
    for name, group in groups(price):
        (dest/name).write_bytes(repeat.merge(raw/price/subdir(name)/panel.labels(k) for k in group))
    for control in panel.cases(panel.CONTROLS):
        name = panel.labels(control)
        require((main/name).read_bytes() == (raw/price/"alternate"/name).read_bytes(),
                f"alternate compiler mismatch {price} {name}")
    a.write(dest/"origins.csv", (x for k in panel.cases(seeds) for x in a.reduce_case(7, k, main/panel.labels(k))))
    with patch.object(panel.run, "ARMS", ("move",)):
        data = a.read(7, dest/"origins.csv", seeds)
        a.write(dest/"summary.csv", a.summary(data, seeds))
    return data


def attrition(out):
    for price, seeds in panel.ARMS.items():
        schedule = panel.run.schedule("move")
        windows = {key: [] for key in schedule}
        for name, _ in groups(price):
            if name == "controls.csv":
                continue
            with (out/price/name).open(newline="") as src:
                for r in csv.DictReader(src):
                    windows[r["phase"], int(r["part"])].append(r)
        for (phase, part), rows in windows.items():
            require([int(r["seed"]) for r in rows] == seeds, "window order")
            started = sum(int(r["ticks"]) > 0 for r in rows)
            ended = sum(int(r["active"]) > 0 for r in rows)
            yield dict(price=price, phase=phase, part=part, n=len(rows), started=started, lost=started-ended,
                       remaining=ended, **{k: sum(int(r[k]) for r in rows)
                                          for k in ("active", "deep", "assessed", "exposure", "actual",
                                                    "altered", "probes", "favors", "avoids")})


def combined(flags, data):
    for flag in flags:
        price, seed = flag["price"], flag["seed"]
        actual = previous.record(flag, data[price])
        source = data[price][seed, "move", "source"]
        yield dict(price=price, seed=seed, active=flag["active"], deep=flag["deep"],
                   depth=source["depth"], response=flag["response"], predict=flag["predict"],
                   depth_predict=flag["depth_predict"],
                   **{k: v for k, v in actual.items() if k != "seed"})


def build(out, raw, sealed):
    inventory(raw)
    out.mkdir()
    flags = list(forecast.predictions(raw))
    with tempfile.TemporaryDirectory() as work:
        new = Path(work)/"predictions.csv"
        a.write(new, flags)
        require(new.read_bytes() == sealed.read_bytes(), "changed forecast")
    data = {price: read_price(out, raw, price) for price in panel.ARMS}
    a.write(out/"attrition.csv", attrition(out))
    rows = list(combined(flags, data))
    a.write(out/"cases.csv", rows)
    cal = list(stats.calibration(rows, stats.historical_rates()))
    scores = list(stats.scores(cal))
    a.write(out/"calibration.csv", cal)
    a.write(out/"scores.csv", scores)
    enrichment = list(stats.enrichment(scores))
    paired = list(stats.paired(rows))
    require(len(enrichment) + len(paired) == stats.FAMILY, "test family")
    a.write(out/"enrichment.csv", enrichment)
    a.write(out/"paired.csv", paired)
    a.write(out/"drivers.csv", (dict(price=price, denominator=panel.DENOMINATOR[price], cases=len(seeds),
                                     alternate=len(panel.CONTROLS), sha256=sha256(panel.source(price)).hexdigest())
                                for price, seeds in panel.ARMS.items()))


def files(root):
    return {p.relative_to(root) for p in root.rglob("*") if p.is_file()}


def same(first, second):
    require(files(first) == files(second), "changed file list")
    for rel in sorted(files(first)):
        require((first/rel).read_bytes() == (second/rel).read_bytes(), "changed " + str(rel))


def verify(out, raw=None, sealed=FLAGS, *, verbose=True):
    with tempfile.TemporaryDirectory() as work:
        temp = Path(work)
        copy = temp/"raw"
        for price in panel.ARMS:
            for name, group in groups(price):
                folder = copy/price/subdir(name)
                folder.mkdir(parents=True, exist_ok=True)
                repeat.split((out/price/name).read_bytes(), group, folder)
        if raw:
            same(copy, raw)
        build(temp/"new", copy, sealed)
        same(out, temp/"new")
    if not verbose:
        return
    print("Verified", len(panel.SEEDS), "assigned starts,", len(panel.ARMS["standard"]),
          "matched price references and", len(panel.ARMS)*len(panel.CONTROLS), "compiler checks.")
    for name in ("scores", "enrichment", "paired"):
        print((out/(name + ".csv")).read_text().strip())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path, nargs="?", default=HERE/"data")
    cli.add_argument("--archive", type=Path, help="earlier How Memory Evolved evidence ZIP")
    cli.add_argument("--raw", type=Path, help="compare regenerated raw files")
    cli.add_argument("--predictions", type=Path, default=FLAGS, help="previously sealed forecast file")
    cli.add_argument("--build", action="store_true", help="generate into an unused output path")
    args = cli.parse_args()
    panel.check_keys(args.archive)
    if args.build:
        require(args.raw is not None, "provide --raw to build")
        build(args.out, args.raw, args.predictions)
    verify(args.out, args.raw, args.predictions)
