"""Reproduce the coordinate comparison in a disposable W32 build."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[6]))
from examples.research.duet.experience.filters.inheritance import analyze as a, run as r
from examples.research.duet.experience.opening import follow, long_analysis
from examples.research.duet.experience.origin_link.trace import require

ARMS = ("fixed_IR", "fixed_local", "fixed_global", "ordinary_IR",
        "ordinary_local", "ordinary_global", "ordinary_reflected")
CONTROL = {"fixed_global": "fixed_IR", "ordinary_reflected": "ordinary_IR"}
META = ("field arm births mixed_births checked_actions first_step uid slot ir_action new_action "
        "parent0 entry_copy0 switched0 parent1 entry_copy1 switched1 terminal_check").split()
HEADER = ["field", "encoding", *follow.HEADER]


def customize(cu, level, opening, alt):
    r.source.customize(cu, level, opening, alt)
    path = opening.parent/"growth/genome.hpp"
    text = r.build.replace(path, path.read_text(), "struct Strand {", """inline bool swapped_address[length(6)]{};
inline bool reflected_steps = false;
struct Strand {""")
    text = r.build.replace(path, text, "int(b)+(r[h]&1024u ? 1 : -1)",
                           "int(b)+((bool(r[h]&1024u) != (reflected_steps && swapped_address[site])) ? 1 : -1)")
    path.write_text(text)
    path = opening.parent/"growth/field.hpp"
    path.write_text(r.build.replace(path, path.read_text(), "        levels::split_fee(z,actions);", """
        if constexpr (requires { observer.choices(tick, site, id, actions); })
            observer.choices(tick, site, id, actions);
        levels::split_fee(z,actions);"""))


def observation_input(fields):
    edits = r.edits()
    lines = []
    for mode in ("IR", "invert"):
        lines.append(str(len(edits[mode])))
        for edit in edits[mode]:
            lines.append(" ".join(map(str, edit[:-1])))
    with (HERE.parent/"data/entry.csv").open(newline="") as src:
        selected = [x["uid"] for x in csv.DictReader(src) if x["kind"] == "joint"]
    require(len(selected) == 191, "wrong sample size")
    return "\n".join([*lines, *selected, *map(str, fields)])+"\n"


def launch(out, jobs):
    require(1 <= jobs <= 2, "worker limit")
    out.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(jobs) as pool:
        exe = r.build.build(Path(work), source=HERE/"panel.cpp", customize=customize)

        def one(i):
            path = out/str(i)
            path.mkdir()
            fields = r.FIELDS[i::jobs]
            with (path/"windows").open("x") as windows, (path/"audit").open("x") as audit:
                subprocess.run([exe, path/"prefix", path/"source"], text=True, check=True,
                               stdout=windows, stderr=audit, input=observation_input(fields))
            return collect(path, fields)

        tasks = list(pool.map(one, range(jobs)))
    for i, name, columns in ((0, "windows.csv", HEADER), (1, "audit.csv", META)):
        combined = [row for key in r.FIELDS for task in tasks for row in task[i] if row[0] == str(key)]
        r.save(out/name, columns, combined)


def collect(path, fields):
    for name, digest in (("prefix", r.PREFIX), ("source", r.s.SOURCE)):
        require(sha256((path/name).read_bytes()).hexdigest() == digest, "mismatched "+name)
    rows = list(csv.reader((path/"windows").read_text().splitlines()))
    log = list(csv.reader((path/"audit").read_text().splitlines()))
    n = (path/"source").stat().st_size
    require(log.pop(0) == [f"{n} {n}"], "source offsets")
    require([[r.PREFIX, *q] for q in rows[:24]] == a.read(HERE.parent/"data/development.csv",
                                                           follow.HEADER), "development changed")
    expected = [[str(key), arm] for key in fields for arm in ARMS]
    require([x[:2] for x in log] == expected, "audit coverage")
    require([x[:2] for x in rows[24:]] == [y for y in expected for _ in range(4)], "panel coverage")
    return [[*row[:2], r.PREFIX, *row[2:]] for row in rows[24:]], log


def verify(root, save=False):
    data = HERE.parent/"data"
    dev = a.read(data/"development.csv", follow.HEADER)
    published = a.read(data/"windows.csv", ["field", "mode", *follow.HEADER])
    entry = a.read(data/"entry.csv", ["uid", "age", "width0", "width1", "kind"])
    joint = {int(row[0]): int(row[4] == "joint") for row in entry}
    windows = a.read(root/"windows.csv", HEADER)
    audit = a.read(root/"audit.csv", META)
    require(len(windows) == 4*len(audit) == 4*len(r.FIELDS)*len(ARMS), "panel length")
    summaries = []
    for key in r.FIELDS:
        blocks = {}
        for arm in ARMS:
            index = len(summaries)
            block = windows[4*index:4*index+4]
            diag = audit[index]
            require(all(row[:2] == [str(key), arm] for row in block + [diag]), "key or arm mismatch")
            counts = dict(zip(META[2:], map(int, diag[2:]), strict=True))
            blocks[arm] = [row[2:] for row in block]
            t = long_analysis.validate(r.s.SEED, "S2400", dev+blocks[arm], solo=True)
            steps = [t["hard", i] for i in range(1, 5)]
            total = {k: sum(q[k] for q in steps) for k in (
                "ticks", "decisions", "births", "point_changes", "up_attempts", "down_attempts")}
            require(counts["births"] == total["births"] and 0 <= counts["mixed_births"] <= counts["births"]
                    and 1 <= counts["checked_actions"] <= total["decisions"], "observer counts")
            if not arm.endswith("_local"):
                require(counts["mixed_births"] == 0, "unexpected mixed ancestry")
            if arm.startswith("fixed_"):
                require(total["point_changes"] == total["up_attempts"] == total["down_attempts"] == 0,
                        "memory mutation persisted")
            if arm in ("ordinary_IR", "ordinary_local"):
                mode = "IR" if arm == "ordinary_IR" else "invert"
                require(blocks[arm] == [v[2:] for v in published if v[:2] == [str(key), mode]],
                        "original measurement mismatch")
            require(counts["terminal_check"] == int(arm in CONTROL), "wrong terminal check")
            if arm in CONTROL:
                require(blocks[arm] == blocks[CONTROL[arm]] and not counts["first_step"],
                        "conjugate control diverged")
            first = counts["first_step"]
            if first:
                require(not arm.endswith("_IR") and 57600 < first <= 57600+total["ticks"]
                        and 0 <= counts["slot"] < 512 and counts["uid"] > max(joint)
                        and 0 < counts["parent0"] < counts["parent1"] < counts["uid"]
                        and 0 <= counts["ir_action"] < 7 and 0 <= counts["new_action"] < 7
                        and counts["ir_action"] != counts["new_action"], "divergence chronology")
                for i in range(2):
                    uid = counts[f"entry_copy{i}"] // 2
                    require(uid in joint and counts[f"switched{i}"] ==
                            (joint[uid] if arm.endswith("_local") else 1), "switch ancestry")
            else:
                require(counts["checked_actions"] == total["decisions"]
                        and all(counts[k] == -1 for k in ("slot","ir_action","new_action"))
                        and not any(counts[k] for k in ["uid", *META[10:16]]), "unchanged tape")
            summaries.append(dict(field=key, arm=arm, end=57600+total["ticks"], alive=steps[-1]["active"],
                                  **total, mixed_births=counts["mixed_births"], first_step=first,
                                  first_uid=counts["uid"], first_mixed=int(counts["switched0"] != counts["switched1"])))
    if save:
        r.s.save(root/"episodes.csv", summaries)
    else:
        with tempfile.TemporaryDirectory() as work:
            fresh = Path(work)/"episodes.csv"
            r.s.save(fresh, summaries)
            require(fresh.read_bytes() == (root/"episodes.csv").read_bytes(), "summary changed")
    for mode in ARMS:
        group = [v for v in summaries if v["arm"] == mode]
        print(mode, "alive", sum(bool(v["alive"]) for v in group),
              "different", sum(bool(v["first_step"]) for v in group),
              "mixed first", sum(v["first_mixed"] for v in group),
              "decisions", sum(v["decisions"] for v in group))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path, nargs="?", help="generate into a new directory, then verify")
    cli.add_argument("--jobs", type=int, default=1)
    args = cli.parse_args()
    if args.out:
        launch(args.out, args.jobs)
    verify(args.out or HERE, bool(args.out))
