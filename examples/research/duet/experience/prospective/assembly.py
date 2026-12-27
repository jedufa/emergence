"""Classify unmodified transmissions in replayed intact worlds."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[4]))
from examples.research.duet.experience.prospective import study

GROUPS = ("founder", "nonpositive", "point", "resize", "parental", "edited", "exact", "unique")
VALUES = ("births", "living", "probes", "favors", "avoids", "different")
EVENT = "step child pa pb a b parent_a parent_b score00 score01 score10 score11".split()
COUNTS = ["no_parents", "no_other_draw", "both"]
CONTEXT = ["tick", "site", "balance", "harvest"]+["born_"+v for v in EVENT]+[
    mode+str(i) for mode in ("gain", "loss") for i in range(6)]
EXTRA = EVENT+COUNTS+CONTEXT+[g+"_"+v for g in GROUPS for v in VALUES]
MARK = study.HEADER.index("ticks")
HEADER = study.HEADER[:MARK]+EXTRA+study.HEADER[MARK:]


def draw_index(event):
    a, b = event["a"], event["b"]
    scores = [event[k] for k in EVENT[-4:]]
    if not (0 < event["pa"] < event["child"] and 0 < event["pb"] < event["child"]
            and event["pa"] != event["pb"] and -6 <= event["parent_a"] <= 0
            and -6 <= event["parent_b"] <= 0 and a in (0, 1) and b in (0, 1)
            and all(-6 <= x <= 6 for x in scores) and scores[2*a+b] > 0
            and sum(x > 0 for x in scores) == 1):
        raise ValueError("invalid unique draw")
    return 2*a+b


def check_context(case, v, births):
    chosen = draw_index({k: case["born_"+k] for k in EVENT})
    if not (v["start"] < case["tick"] <= v["start"]+v["ticks"]
            and (case["tick"]-1) % 19 == 7 and 0 < case["born_step"] <= case["tick"]-3
            and 256 < case["born_child"] <= 256+births and 0 <= case["site"] < 1024
            and abs(case["harvest"]) >= 2
            and 1 <= case["balance"]+1-abs(case["harvest"])
            and case["balance"]+1+abs(case["harvest"]) <= 1023):
        raise ValueError("incorrect paired context")
    for i in range(6):
        a, b = case["gain"+str(i)], case["loss"+str(i)]
        if not (0 <= a < 7 and 0 <= b < 7 and (a == 5 and b != 5) == (i == chosen)):
            raise ValueError("decision also found in an alternative, or missing in the child")


def validate(seed, rows, baseline):
    if len(rows) != 28 or any(len(r) != len(HEADER) for r in rows):
        raise ValueError("incomplete assembly data")
    actual = study.validate((seed, "intact"), [r[:MARK]+r[MARK+len(EXTRA):] for r in rows])
    if actual != baseline:
        raise ValueError("trajectory differs from the original intact run")
    data = []
    example = witness = None
    live = {k: 256*int(k == "founder") for k in GROUPS}
    prior_births = 0
    for part, (r, reference) in enumerate(zip(rows, actual), 1):
        extra = dict(zip(EXTRA, map(int, r[MARK:MARK+len(EXTRA)])))
        event = {k: extra[k] for k in EVENT}
        if event["child"]:
            if example is None:
                i = event["child"]
                draw_index(event)
                if not (reference["start"] < event["step"] <= reference["start"]+reference["ticks"]
                        and 256+prior_births < i <= 256+prior_births+reference["births"]
                        and extra["unique_births"] > 0):
                    raise ValueError("unique draw not in its birth window")
                example = event
            if example != event:
                raise ValueError("example changed after selection")
        elif example or any(event.values()) or extra["unique_births"]:
            raise ValueError("missing first unique draw")
        prior_births += reference["births"]
        grouped = {g: {v: extra[g+"_"+v] for v in VALUES} for g in GROUPS}
        for g, w in grouped.items():
            b, a = w["births"], w["living"]
            if not (min(w.values()) >= 0 and a <= live[g]+b and (g != "founder" or not b)
                    and w["favors"]+w["avoids"] <= w["different"] <= w["probes"]
                    and (not w["probes"] or live[g]+b)):
                raise ValueError("invalid cohort accounting")
            live[g] = a
        for k in VALUES:
            total = reference["active" if k == "living" else k]
            if part < 22 and k not in ("births", "living"):
                total = 0
            if sum(w[k] for w in grouped.values()) != total:
                raise ValueError("cohorts do not reconcile to the intact measurements")
        left, right, both = [extra[k] for k in COUNTS]
        n = grouped["unique"]["favors"]
        if not (0 <= both <= min(left, right) and left+right-both <= n):
            raise ValueError("inconsistent decision subset counts")
        case = {k: extra[k] for k in CONTEXT}
        if witness is not None:
            if witness != case:
                raise ValueError("selected decision changed")
        elif both:
            check_context(case, reference, prior_births)
            witness = case
        elif any(case.values()):
            raise ValueError("decision recorded before its window")
        grouped["unique"].update({k: extra[k] for k in COUNTS})
        data.append(grouped)
    return data, example, witness


def decode(path, panel):
    with path.open(newline="") as stream:
        r = csv.reader(stream)
        if next(r, None) != HEADER:
            raise ValueError("wrong assembly header")
        for seed, baseline in panel:
            rows = [next(r, []) for _ in range(28)]
            data, event, case = validate(seed, rows, baseline["intact"])
            yield seed, data, event, case
        if next(r, None) is not None:
            raise ValueError("extra assembly rows")


def run(path, panel, jobs):
    t = time.monotonic()
    with tempfile.TemporaryDirectory() as work, path.open("x", newline="") as f:
        exe = Path(work)/"assembly"
        subprocess.run(["g++", "-std=c++20", "-fno-strict-aliasing", "-O3",
                        "-DDUET_UNITS=2", HERE/"assembly.cpp", "-o", exe], check=True)

        def one(case):
            seed, matched = case
            text = subprocess.check_output([exe], input=f"{seed}\n", text=True)
            rows = list(csv.reader(text.splitlines()))
            validate(seed, rows, matched["intact"])
            return rows

        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(HEADER)
        with ThreadPoolExecutor(jobs) as pool:
            for n, rows in enumerate(pool.map(one, panel), 1):
                writer.writerows(rows)
                f.flush()
                print(f"{n}/{len(panel)} matched in {time.monotonic()-t:.1f}s",
                      file=sys.stderr, flush=True)


def summarize(replays):
    for phase, start, stop in (("source", 0, 24), ("challenge", 24, 28)):
        for name in GROUPS:
            rows = [w[name] for _, d, _, _ in replays for w in d[start:stop]]
            sums = {k: sum(w[k] for w in rows) for k in VALUES if k != "living"}
            active = [d[stop-1][name]["living"] for _, d, _, _ in replays]
            yield {"phase": phase, "group": name,
                   "origins": sum(any(w[name]["births"] for w in d[start:stop]) for _, d, _, _ in replays),
                   **sums, "living": sum(active), "present": sum(a > 0 for a in active),
                   **{k: sum(w[k] for w in rows) if name == "unique" else "" for k in COUNTS}}


def examples(replays):
    for seed, d, event, case in replays:
        yield {"seed": seed, **(event or dict.fromkeys(EVENT, 0)),
               **{k: sum(w["unique"][k] for w in d) for k in COUNTS},
               **(case or dict.fromkeys(CONTEXT, 0))}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("panel", type=Path, help="prospective panel from study.py")
    cli.add_argument("path", type=Path, help="read or create the replay data")
    cli.add_argument("--jobs", type=int, choices=range(1, 9), default=1)
    cli.add_argument("--read", action="store_true")
    cli.add_argument("--examples", action="store_true")
    cli.add_argument("--one", choices=range(32), type=int, metavar="INDEX",
                     help="use a single-origin panel created with the same --one index")
    args = cli.parse_args()
    seeds = study.KEYS if args.one is None else [study.KEYS[args.one]]
    panel = list(study.decode(args.panel, seeds))
    if not args.read:
        run(args.path, panel, args.jobs)
    data = list(decode(args.path, panel))
    rows = list(examples(data) if args.examples else summarize(data))
    writer = csv.DictWriter(sys.stdout, rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
