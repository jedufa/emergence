"""Descriptive totals for the price report, with no additional significance tests."""
import csv
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[6]))
from examples.research.duet.experience.headroom.from_birth.transfer import panel, audit


def records(price):
    with (HERE/"data"/price/"origins.csv").open(newline="") as src:
        items = {(int(r["seed"]), r["phase"]): r for r in csv.DictReader(src)}
    panel.require(len(items) == 5*len(panel.ARMS[price]), "origin coverage")
    return items


def charges(arms):
    keys = panel.ARMS["standard"]
    for price, rows in arms.items():
        subset = [rows[k, "source"] for k in keys]
        def mean_fraction(name):
            return sum(audit.a.ratio(int(r[name]), int(r["active"])) for r in subset)/len(keys)
        yield dict(price=price, n=len(keys), active=sum(int(r["active"]) > 0 for r in subset),
                   mean_width=mean_fraction("power"), mean_depth_fraction=mean_fraction("deep"),
                   **{name: sum(int(r[name]) for r in subset)
                      for name in ("decisions", "exposure", "actual", "births")})


def substitutions(arms):
    for price, rows in arms.items():
        intact = [k for k in panel.ARMS[price] if int(rows[k, "hard"]["active"]) > 0]
        for phase in ("recent", "target", "older"):
            cases = [rows[k, phase] for k in intact]
            durations = [int(x["ticks"]) for x in cases]
            yield dict(price=price, phase=phase, intact_survivors=len(intact),
                       retained=sum(int(r["active"]) > 0 for r in cases),
                       score_changed=sum(int(r["altered"]) > 0 for r in cases),
                       earliest=min(durations, default=""), latest=max(durations, default=""))


def build(out):
    arms = {price: records(price) for price in panel.ARMS}
    out.mkdir()
    audit.a.write(out/"charges.csv", charges(arms))
    audit.a.write(out/"replacements.csv", substitutions(arms))


if __name__ == "__main__":
    target = HERE/"descriptive"
    if sys.argv[1:] == ["--build"]:
        build(target)
    elif sys.argv[1:]:
        raise SystemExit("Use --build to generate the descriptive tables or omit it to verify.")
    with tempfile.TemporaryDirectory() as work:
        new = Path(work)/"tables"
        build(new)
        audit.same(target, new)
    for path in sorted(target.glob("*.csv")):
        print(path.read_text().strip())
