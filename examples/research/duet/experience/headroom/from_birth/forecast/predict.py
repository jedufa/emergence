"""Seal the two forecasts using only each key's first 24 developmental windows."""
import argparse
import csv
from hashlib import sha256
from io import StringIO
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[6]))
from examples.research.duet.experience.headroom.from_birth.forecast import panel
from examples.research.duet.experience.headroom.from_birth import analyze as a

require = panel.require


def flags(favors, avoids, probes, deep, active):
    require(min(favors, avoids, probes, deep, active) >= 0 and
            favors + avoids <= probes and deep <= active <= 512, "forecast counts")
    return (int(probes > 0 and 200*(favors - avoids) >= 3*probes),
            int(active > 0 and 3*deep >= active))


def prediction(seed, raw):
    # This stream may end immediately after the developmental rows.
    prefix = b"".join(raw.readline() for _ in range(25))
    rows = csv.DictReader(StringIO(prefix.decode("ascii")))
    require(rows.fieldnames == panel.run.HEADER, "forecast header")
    records = list(rows)
    require(len(records) == 24 and prefix.endswith(b"\n"), "incomplete development")
    tick, live = 0, 256
    for part, r in enumerate(records, 1):
        require((r["lag"], r["seed"], r["arm"], r["phase"], r["part"]) ==
                ("7", str(seed), "move", "source", str(part)), "development order")
        n, t = int(r["active"]), int(r["ticks"])
        require(int(r["start"]) == tick and bool(live) == bool(t) and
                0 <= t <= 2400 and 0 <= n <= 512 and (not n or t == 2400), "development time")
        tick, live = tick+t, n

    def late(col):
        return sum(int(v[col]) for v in records[21:])

    f, g, n = map(late, ("favors", "avoids", "probes"))
    deep = int(records[-1]["deep"])
    voted, benchmark = flags(f, g, n, deep, live)
    return dict(seed=seed, development_sha256=sha256(prefix).hexdigest(),
                active=live, deep=deep, favors=f, avoids=g, probes=n, response=a.ratio(f-g, n),
                predict=voted, depth_predict=benchmark)


def compute(main, out):
    records = []
    for case in panel.CASES:
        with (main/panel.repeat.labels(case)).open("rb") as src:
            records.append(prediction(case[0], src))
    a.write(out, records)
    return records


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("raw", type=Path, help="directory containing main/")
    cli.add_argument("out", type=Path, help="new file for the forecasts")
    args = cli.parse_args()
    require(not args.out.exists(), "choose a new path")
    rows = compute(args.raw/"main", args.out)
    print("Predictions", len(rows), "response flags", sum(r["predict"] for r in rows),
          "depth flags", sum(r["depth_predict"] for r in rows))
    print("SHA-256", sha256(args.out.read_bytes()).hexdigest())
