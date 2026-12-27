"""Can memory emerge from an empty controller? Run the fixed panel or a single path."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
if __package__:
    from ..unforced.study import CASE, KEYS, OUTPUT, exact
else:
    sys.path.insert(0, str(HERE.parents[4]))
    from examples.research.duet.experience.unforced.study import CASE, KEYS, OUTPUT, exact

PREPARED = [3200000023+12289*i for i in range(32)]
TASKS = ("blocks", "alternating", "unforced")
HEADER = ("seed task phase part start first_unit first_path first_needed born empty_births "
          "empty_now loci_now "+OUTPUT).split()


def cases():
    return ([(s, kind) for s in PREPARED for kind in TASKS[:2]]+
            [(s, "unforced") for s in KEYS])


def schedule(solo):
    return ([("source", i) for i in range(1, 25)] +
            [(phase, i) for phase in (("hard",) if solo else ("short", "hard"))
             for i in range(1, 5)])


def validate(key, rows, solo=False):
    if len(rows) != len(schedule(solo)):
        raise ValueError("incomplete case")
    data = {}
    need = 3 if key[1] == "alternating" else 2
    for (phase, part), r in zip(schedule(solo), rows):
        if len(r) != len(HEADER) or r[:4] != list(map(str, (*key, phase, part))):
            raise ValueError("wrong identity or order")
        v = dict(zip(HEADER[4:], map(int, r[4:])))
        source = phase == "source"
        prior = (data[phase, part-1] if part > 1 else None if source else data["source", 24])
        start = prior["start"]+prior["ticks"] if prior else 0
        duration = 2400 if source else 3600
        b, t, a = v["births"], v["ticks"], v["active"]
        old_births, old_empty = ((prior["born"], prior["empty_births"]) if prior else (0, 0))
        if not (min(v.values()) >= 0 and v["start"] == start and t <= duration
                and bool(t) == bool(prior["active"] if prior else 256)
                and (not a or t == duration) and a <= 512 and v["breeders"] <= b
                and t <= v["decisions"] <= 512*t and v["born"] == old_births+b
                and old_empty <= v["empty_births"] <= old_empty+b
                and v["additions"] <= v["up_attempts"] and v["deletions"] <= v["down_attempts"]
                and v["up_attempts"]+v["down_attempts"] <= 2*b
                and (t or not any(map(int, r[10:])))):
            raise ValueError("bad demography")
        for field in ("first_unit", "first_path", "first_needed"):
            old = prior[field] if prior else 0
            if (old and v[field] != old) or (not old and v[field] and not start < v[field] <= start+t):
                raise ValueError("inconsistent timestamp")
        populated = a-v["empty_now"]
        if not (bool(v["first_unit"]) == (v["born"] > v["empty_births"])
                and (not v["first_path"] or 0 < v["first_unit"] < v["first_path"])
                and (not v["first_needed"] or 0 < v["first_path"] <= v["first_needed"])
                and 0 <= v["deep"] <= v["wide"] <= populated <= v["power"] <= 6*populated
                and v["power"] <= v["copied"] <= 2*v["power"]
                and 10*v["copied"] <= v["loci_now"] <= 15*v["copied"]
                and v["oldest"] <= v["largest"] <= 6
                and (v["first_needed"] or not (v["different"] or v["deep"]))
                and bool(v["deep"]) == (v["oldest"] >= need)
                and (not v["checks"] if phase == "short" else not v["altered"])
                and v["favors"]+v["avoids"]+v["same"] == v["probes"]
                and v["favors"]+v["avoids"] <= v["different"] <= v["probes"]-v["weak"]):
            raise ValueError("invalid growth or probe counts")
        data[phase, part] = v
    return data


def run(path, keys, jobs=1, solo=False):
    start = time.monotonic()
    with tempfile.TemporaryDirectory() as work, path.open("x", newline="") as out:
        exe = Path(work)/"world"
        subprocess.run(["g++", "-std=c++20", "-fno-strict-aliasing", "-O3",
                        "-DDUET_UNITS=2", HERE/"world.cpp", "-o", exe], check=True)

        def one(key):
            text = subprocess.check_output([exe], input=f"{key[0]} {key[1]} {int(solo)}\n", text=True)
            rows = list(csv.reader(text.splitlines()))
            validate(key, rows, solo)
            return rows

        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(HEADER)
        with ThreadPoolExecutor(jobs) as pool:
            for i, rows in enumerate(pool.map(one, keys), 1):
                writer.writerows(rows)
                out.flush()
                if i % 4 == 0 and (i <= 64 or i % 64 == 0):
                    print(f"{i}/{len(keys)} validated in {time.monotonic()-start:.1f}s",
                          file=sys.stderr, flush=True)


def decode(path, keys, solo=False):
    with path.open(newline="") as f:
        reader = csv.reader(f)
        if next(reader, None) != HEADER:
            raise ValueError("wrong header")
        for key in keys:
            rows = [next(reader, []) for _ in schedule(solo)]
            yield key, validate(key, rows, solo)
        if next(reader, None) is not None:
            raise ValueError("unexpected extra rows")


def effects(path):
    results = {kind: [] for kind in TASKS}
    for (_, task), data in decode(path, cases()):
        hard = data["hard", 4]["active"] > 0
        short = data["short", 4]["active"] > 0
        results[task].append((hard, short))
    for task, pairs in results.items():
        wins, losses = pairs.count((True, False)), pairs.count((False, True))
        p = exact(wins, losses)
        yield dict(task=task, n=len(pairs), hard=sum(h for h, s in pairs), short=sum(s for h, s in pairs),
                   wins=wins, losses=losses, ties=len(pairs)-wins-losses,
                   exact_p=p, family_p=min(1., p*len(TASKS)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--jobs", type=int, default=1, choices=range(1, 9))
    select = cli.add_mutually_exclusive_group()
    select.add_argument("--one", type=int, metavar="INDEX")
    select.add_argument("--discovery", action="store_true")
    cli.add_argument("--task", choices=TASKS, default="blocks")
    args = cli.parse_args()
    solo = args.discovery or args.one is not None
    keys = cases()
    if args.discovery:
        keys = [(CASE, "unforced")]
    elif solo:
        seeds = KEYS if args.task == "unforced" else PREPARED
        if not 0 <= args.one < len(seeds):
            cli.error("index outside requested task")
        keys = [(seeds[args.one], args.task)]
    if not args.check:
        run(args.output, keys, args.jobs, solo)
    if solo:
        key, data = list(decode(args.output, keys, True))[0]
        v = data["hard", 4]
        print(*key, "First unit, motor path, target depth, survivors")
        print(v["first_unit"], v["first_path"], v["first_needed"], v["active"])
    else:
        rows = list(effects(args.output))
        writer = csv.DictWriter(sys.stdout, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
