"""Recompute the registered matched survival contrasts and verify all retained rows."""
import argparse
import csv
from fractions import Fraction
from hashlib import sha256
from io import StringIO
import json
from math import comb
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[6]))
from examples.research.duet.experience.duplication.delay import verify as original
from examples.research.duet.experience.duplication.delay.matched import study

DATA = HERE/"data"
REGISTRATION = "9fc73029457d1da38eb3653e429ab6e9b634425b"
CONTROLS = ("ordinary", "sham")
check, a = study.check, study.a


def exact(values, directional):
    """Test sign balance. The magnitude enters the effect size but not the tail."""
    n = len(values)
    check(n == study.N and all(-2 <= v <= 2 for v in values), "contrast coverage")
    wins, losses = sum(v > 0 for v in values), sum(v < 0 for v in values)
    d = wins + losses
    tail = sum(comb(d, j) for j in range(min(wins, losses)+1))
    p = min(Fraction(1), Fraction(2*tail, 1 << d))
    adjusted = min(Fraction(1), 6*p)
    return dict(assigned=n, positive=wins, negative=losses, tied=n-d,
                histogram={str(k):values.count(k) for k in range(-2,3)},
                difference_pp=round(100*sum(values)/n, 6), p=float(p), adjusted=float(adjusted),
                passed=adjusted < Fraction(1,20) and (not directional or wins > losses))


def pair(block):
    seed, field = block[0]["seed"], block[0]["field"]
    flags = {r["sensor"]+"_"+r["arm"]:int(r["normal_active"] > 0) for r in block}
    contrasts = {}
    for control in CONTROLS:
        suffix = "_vs_"+control
        for sensor in study.SENSORS:
            contrasts[sensor+suffix] = flags[sensor+"_delay"] - flags[sensor+"_"+control]
        contrasts["interaction"+suffix] = contrasts["intake"+suffix] - contrasts["energy"+suffix]
    return dict(seed=seed, field=field, **flags, **contrasts)


def group(rows):
    def count(k):
        return sum(r[k] > 0 for r in rows)

    both = [r for r in rows if r["normal_active"] and r["novel_active"]]
    exceptions = [r["seed"] for r in both if r["flat_active"] or r["novelflat_active"]]
    return dict(assigned=len(rows), entered=count("active"), early_losses=len(rows)-count("active"),
                survived=count("normal_active"), cut=count("cut_active"), flat=count("flat_active"),
                novel=count("novel_active"), novelflat=count("novelflat_active"),
                both_fields=len(both), both_flat_losses=len(both)-len(exceptions),
                exceptions=exceptions if rows[0]["arm"] == "delay" else [])


def no_edit_controls(rows):
    """No clock can differ before the first physical timing edit in either arm."""
    checked = 0
    check(len(rows) % 3 == 0, "partial control triad")
    for start in range(0, len(rows), 3):
        ordinary, sham, delay = triad = rows[start:start+3]
        check(tuple(r["arm"] for r in triad) == a.ARMS, "incorrect triad order")
        if sham["edits"] and delay["edits"]:
            continue
        checked += 1
        for name in a.HEADER:
            if name == "arm":
                continue
            check(sham[name] == delay[name], f"no-edit sham/delay mismatch at {start}, {name}")
            if name not in ("opportunities", "proposals", "eligible"):
                check(ordinary[name] == sham[name], f"no-edit ordinary mismatch at {start}, {name}")
    return checked


def analyze(rows):
    check([study.key(r) for r in rows] == list(study.assignments()), "expected ordered founder blocks")
    groups = {s+"_"+arm:group([r for r in rows if (r["sensor"], r["arm"]) == (s, arm)])
              for s in study.SENSORS for arm in a.ARMS}
    pairs = [pair(rows[i:i+6]) for i in range(0, len(rows), 6)]
    tests = {}
    for case in (*study.SENSORS, "interaction"):
        for control in CONTROLS:
            name = case+"_vs_"+control
            tests[name] = exact([p[name] for p in pairs], case != "energy")

    def total(k):
        return sum(r[k]+sum(r[b+"_"+k] for b in a.BRANCHES) for r in rows)

    summary = dict(schema="duet.delay.matched.v1", registration=REGISTRATION,
                   founders=len(pairs), assigned=len(rows), groups=groups, tests=tests,
                   world_ticks=total("ticks"), decisions=total("decisions"),
                   no_edit_triads=no_edit_controls(rows),
                   scope="All assigned CPU founders, survival at tick 72000. Repeated fields are dependent. "
                         "Six exact sign tests, Bonferroni adjusted. Interaction tests signs, effects retain magnitudes.")
    stream = StringIO()
    writer = csv.DictWriter(stream, fieldnames=pairs[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(pairs)
    return summary, stream.getvalue().encode("ascii")


def verify(folder=DATA, record=False):
    """Validate identities, coverage, row invariants and alternate builds before reducing."""
    folder = Path(folder)
    inputs = ("identity.json", "main.csv", "alt.csv")
    digests = {name:study.digest(folder/name) for name in inputs}
    frozen = study.identity()
    identity = (json.dumps(frozen, sort_keys=True, indent=2)+"\n").encode()
    check((folder/"identity.json").read_bytes() == identity, "source or registration identity drift")
    for mode in study.MODES:
        original.check_sources(study.ARCHIVE/(mode+".sources"), mode=="alt")
        controls = study.checked_table(study.ARCHIVE/("controls-"+mode+".csv"), study.native.CONTROLS)
        study.native.verify_controls(controls)
    rows = study.checked_table(folder/"main.csv", study.assignments())
    control = study.alternate(rows)
    check(a.read(folder/"alt.csv") == control, "alternate disagreement")
    summary, pairs = analyze(rows)
    summary.update(alternate_rows=len(control), sha256={**digests, "pairs.csv":sha256(pairs).hexdigest()})
    check(all(study.digest(folder/name) == h for name, h in digests.items()), "panel changed during audit")
    for name, content in (("pairs.csv", pairs),
                          ("summary.json", (json.dumps(summary, indent=2, sort_keys=True)+"\n").encode())):
        path = folder/name
        if record:
            study.native.save(path, content)
        check(path.read_bytes() == content, "incorrect "+name)
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", nargs="?", type=Path, default=DATA)
    cli.add_argument("--record", action="store_true", help="create missing derived files in a private replay")
    args = cli.parse_args()
    if args.record and args.folder.resolve().is_relative_to(study.ROOT):
        cli.error("record only outside the checkout")
    print(json.dumps(verify(args.folder, args.record), sort_keys=True, separators=(",", ":")))
