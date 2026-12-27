"""Check the first divergence and restoration of a short-lived carrier."""
import argparse
import csv
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[4]))
from examples.research.duet.experience.prospective import study

SEED, UID, START, TURN = 3670150464, 98034, 32433, 32437
MODES = ("intact", "first", "replay_all", "replay_one", "reverse_one")


def run(path):
    with tempfile.TemporaryDirectory() as work, path.open("x") as f:
        exe = Path(work)/"childless"
        subprocess.run(["g++", "-std=c++20", "-fno-strict-aliasing", "-O3",
                        "-DDUET_UNITS=2", HERE/"childless.cpp", "-o", exe], check=True)
        subprocess.run([exe], stdout=f, check=True)


def validate(path, panel):
    baseline = dict(panel)[SEED]
    fields = study.OUTPUT.split()
    windows = {m: [] for m in MODES}
    choices = {m: [] for m in MODES}
    outcomes, comparisons, events = {}, {}, {}
    with path.open(newline="") as stream:
        for record in csv.reader(stream):
            tag, *items = record
            if tag == "window":
                name, index, *counts = items
                part = int(index)
                values = list(map(int, counts))
                if (not 1 <= part <= 28 or len(values) != len(fields)
                        or (name == "common") != (part <= 13)):
                    raise ValueError("invalid window or shared prefix")
                for arm in (MODES if name == "common" else [name]):
                    if arm not in MODES or len(windows[arm])+1 != part:
                        raise ValueError("invalid mode or window order")
                    windows[arm].append(dict(zip(fields, values)))
            elif tag == "carrier":
                name = items[0]
                t, site, energy, action, amount, end = map(int, items[1:])
                if not (name in MODES and t == START+len(choices[name])+1
                        and 0 <= site < 1024 and energy > 0 and end >= 0
                        and energy == (choices[name][-1][-1] if choices[name] else 30)
                        and 0 <= action < 7 and (action == 5 or not amount)):
                    raise ValueError("invalid choice history")
                choices[name].append((t, site, energy, action, amount, end))
            elif tag == "summary":
                name = items[0]
                n, children, forced, changed, elapsed, living = map(int, items[1:])
                if (name not in MODES or name in outcomes or len(windows[name]) != 28
                        or len(choices[name]) != n or not n or choices[name][-1][-1]
                        or not (0 <= changed <= forced and children >= 0)
                        or forced != (0 if name in MODES[:2] else 5 if name == "replay_all" else 1)
                        or sum(v["ticks"] for v in windows[name]) != elapsed
                        or windows[name][-1]["active"] != living):
                    raise ValueError("incomplete or inconsistent endpoint")
                outcomes[name] = dict(mode=name, decisions=n, children=children, forced=forced,
                                      changed=changed, end=elapsed, active=living)
            elif tag == "paired":
                a, b = items[:2]
                row, full, matched = map(int, items[2:])
                if not ((a, b) not in comparisons and 0 <= full <= row <= 6 and 0 <= matched <= 15):
                    raise ValueError("invalid paired states")
                comparisons[a, b] = row, full, matched
            elif tag in ("site", "other", "population", "birth", "death"):
                which = items[0] if tag in ("site", "other") else tag
                v = list(map(int, items[1:] if tag in ("site", "other") else items))
                if tag in ("birth", "death"):
                    which += str(v[1])
                if not TURN <= v[0] <= START+512 or which in events:
                    raise ValueError("duplicate or impossible first event")
                if tag == "other":
                    if (len(v) != 19 or v[1] != v[10] or v[1] == UID
                            or (which != "state" and v[3] != v[12])):
                        raise ValueError("unmatched third party")
                events[which] = v
            else:
                raise ValueError("unknown audit record")
    if set(outcomes) != set(MODES) or set(comparisons) != {
            ("intact", "first"), *((a, b) for a in MODES[:2] for b in MODES[2:])}:
        raise ValueError("missing intervention or state comparison")
    for a in MODES[:2]:
        expected = baseline[a]
        if (expected[-1]["uid"] != UID or expected[-1]["first_flip"] != TURN
                or outcomes[a]["children"] or outcomes[a]["decisions"] != expected[-1]["decisions_seen"]
                or windows[a] != [{k: d[k] for k in fields} for d in expected]):
            raise ValueError("the panel did not replay")
    if (choices["intact"][:3] != choices["first"][:3]
            or choices["intact"][3][3] == choices["first"][3][3]
            or choices["intact"] != choices["replay_all"]
            or comparisons["intact", "replay_all"] != (6, 1, 15)
            or windows["intact"] != windows["replay_all"]):
        raise ValueError("action replay did not restore the trajectory")
    for m in MODES:
        outcomes[m]["intact_windows"] = sum(a == b for a, b in zip(windows[m], windows["intact"]))
        outcomes[m]["blocked_windows"] = sum(a == b for a, b in zip(windows[m], windows["first"]))
    return choices, outcomes, comparisons, events


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("panel", type=Path)
    cli.add_argument("trace", type=Path)
    cli.add_argument("--read", action="store_true")
    args = cli.parse_args()
    panel = list(study.decode(args.panel))
    if not args.read:
        run(args.trace)
    _, outcomes, _, _ = validate(args.trace, panel)
    writer = csv.DictWriter(sys.stdout, outcomes["intact"], lineterminator="\n")
    writer.writeheader()
    writer.writerows(outcomes.values())
