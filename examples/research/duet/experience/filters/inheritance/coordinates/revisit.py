"""Exploratory paired replays of the already identified first action changes."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[6]))
from examples.research.duet.experience.filters.inheritance.coordinates import panel as p
from examples.research.duet.experience.filters.inheritance import screen as s
from examples.research.duet.experience.origin_link.trace import require

HEADER = "field comparison encoding step slot uid action age history strand0 strand1 scores".split()


def customize(cu, level, opening, alt):
    p.customize(cu, level, opening, alt)
    long_path = opening/"long.cpp"
    long_path.write_text(p.r.build.replace(long_path, long_path.read_text(), "mild ? 2400 : 3600",
                                           "mild ? 2400 : 32"))
    path = opening.parent/"filters/inheritance/coordinates/panel.cpp"
    source = path.read_text()
    for before, after in (
        ("struct WatchChoice :", '#include "revisit.hpp"\nstruct WatchChoice :'),
        ("    void birth(Arena& z,", """    void charge(Arena& z, uint2 key, int* scores) {
        inspect_choice(z, key, scores);
        LongWatch::charge(z, key, scores);
    }
    void birth(Arena& z,"""),
        ("    while (std::cin >> key) {", """    while (std::cin >> key) {
        field_now = key;
        int n;
        std::cin >> n;
        requests.assign(n, Point{});
        for (auto& q : requests) std::cin >> q.arm >> q.clock >> q.slot >> q.uid;"""),
        ("                auto z = ", "                mode_now = arm;\n                auto z = "),
        ("for (int i = 1; i <= 4; ++i)", "for (int i = 1; i <= 1; ++i)"),
    ):
        source = p.r.build.replace(path, source, before, after)
    path.write_text(source)


def cases(root):
    with (root/"audit.csv").open(newline="") as src:
        return {(row["field"], row["arm"]): row for row in csv.DictReader(src) if int(row["first_step"])}


def examine(out, root):
    points = cases(root)
    lines = []
    for field in p.r.FIELDS:
        selection = [q for (k, _), q in points.items() if int(k) == field]
        lines.append(f"{field} {len(selection)}")
        for q in selection:
            require(int(q["first_step"]) <= 57632, "increase short replay horizon")
            lines.append(" ".join(q[k] for k in ("arm", "first_step", "slot", "uid")))
    with tempfile.TemporaryDirectory() as work:
        tmp = Path(work)
        exe = p.r.build.build(tmp, source=HERE/"panel.cpp", customize=customize)
        with (tmp/"log").open("x") as log:
            subprocess.run([exe, tmp/"prefix", tmp/"source"], text=True, check=True,
                           input=p.observation_input(lines), stdout=subprocess.DEVNULL, stderr=log)
        require(sha256((tmp/"source").read_bytes()).hexdigest() == s.SOURCE, "source changed")
        rows = [r[1:] for r in csv.reader((tmp/"log").read_text().splitlines()) if r[0] == "witness"]
        p.r.save(out, HEADER, rows)


def parse(text):
    n, *v = map(int, text.split())
    require(len(v) == len(s.layout(n)) and all(abs(x) <= 3 for x in v), "allele range")
    return n, tuple(v)


def reorient(pair, flipped):
    def changes(loc):
        return (loc == ("input",1) or loc[:2] == ("motor",1)
                or loc == ("edge",1,0) or (loc[0] == "edge" and loc[1] > 1 and loc[2] == 1))

    return [(n, tuple(-x if switch and changes(loc) else x
                      for loc, x in zip(s.layout(n), values, strict=True)))
            for (n, values), switch in zip(pair, flipped, strict=True)]


def verify(path, root):
    points = cases(root)
    with path.open(newline="") as src:
        raw = list(csv.DictReader(src))
    require(len(raw) == 2*len(points), "probe count")
    for (key, arm), source in points.items():
        records = [x for x in raw if x["field"] == key and x["comparison"] == arm]
        require([v["encoding"] for v in records] == [arm.split("_")[0]+"_IR", arm], "pair identities")
        left, right = records
        require(left["history"] == right["history"] and left["age"] == right["age"], "history changed")
        for v, label in zip(records, ("ir_action", "new_action")):
            require([v[k] for k in ("step", "slot", "uid", "action")] ==
                    [source[k] for k in ("first_step", "slot", "uid", label)], "choice mismatch")
            pair = [parse(v[k]) for k in ("strand0", "strand1")]
            history = tuple(map(int, v["history"].split()))
            require(len(history) == min(6, int(v["age"])), "history length")
            require(s.scores(s.contributions(s.circuit(pair), history, "other")) ==
                    tuple(map(int, v["scores"].split())), "score mismatch")
        # Put each transmitted copy back in the convention of the IR control.
        l = [parse(left[f"strand{i}"]) for i in range(2)]
        r = [parse(right[f"strand{i}"]) for i in range(2)]
        flipped = [int(source[f"switched{i}"]) for i in range(2)]
        changes = s.difference(l, reorient(r, flipped))
        if arm == "fixed_local":
            require(not changes, "unexpected fixed difference")
        if arm == "ordinary_global":
            require(changes, "missing mutation effect")
        if key == str(s.SEED) and arm == "ordinary_local":
            require(flipped == [1, 1] and changes == [(0, 18, 2, 0)], "different original-field mutation")
            require(s.PHYSICAL[18] == ("motor", 1, 6), "different allele address")
            require(left["scores"].split()[:-1] == right["scores"].split()[:-1], "other score changed")
            with (HERE.parent/"data/doses.csv").open(newline="") as src:
                donor = next(x for x in csv.DictReader(src) if x["uid"] == source["parent0"]
                             and x["mode"] == "IR")
            require(source["parent0"] == "170270" and source["entry_copy0"] == "340541"
                    and "1.18.-1.1" in donor["changes"].split(), "source dosage changed")
    print("verified", len(points), "first differences")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, help="write fresh witnesses at a new path")
    cli.add_argument("--root", type=Path, default=HERE)
    args = cli.parse_args()
    if args.out:
        examine(args.out, args.root)
    verify(args.out or HERE/"choices.csv", args.root)
