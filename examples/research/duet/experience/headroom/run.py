"""Run empty-start W32 populations with a fixed budget of mutation proposals."""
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
from examples.research.duet.experience.growth.pilot import OUTPUT
from examples.research.duet.experience.upkeep.run import require

HEADER = ("seed arm phase part start proposals applied linked moved " + OUTPUT).split()
SEEDS = [4140000019 + 27361*i for i in range(48)]
ARMS = ("blank", "link", "move", "six")
CASES = [(seed, arm) for seed in SEEDS for arm in ARMS]
FORKS = ("repeat", "zero", "recent", "target", "older")


def schedule(arm, solo=False):
    branches = [] if solo or arm == "six" else list(FORKS)
    return ([("source", i) for i in range(1, 25)] +
            [(phase, i) for phase in branches + ["hard"] for i in range(1, 5)])


def validate(case, rows, solo=False, *, spec=None):
    seed, arm = case
    cap = 6 if arm == "six" else 12
    data = {}
    spec = schedule(arm, solo) if spec is None else spec
    require(arm in ARMS and len(rows) == len(spec), "arm or row count")
    for (phase, part), r in zip(spec, rows, strict=True):
        require(len(r) == len(HEADER) and r[:4] == [str(seed), arm, phase, str(part)],
                "identity or schedule")
        v = dict(zip(HEADER[4:], map(int, r[4:]), strict=True))
        source = phase == "source"
        prior = data[phase,part-1] if part > 1 else None if source else data["source",24]
        n = prior["active"] if prior else 256
        start = prior["start"] + prior["ticks"] if prior else 0
        duration = 2400 if source else 3600
        t, d, b, a = (v[x] for x in ("ticks", "decisions", "births", "active"))
        require(min(v.values()) >= 0 and v["start"] == start and t <= duration and
                bool(t) == bool(n) and (not a or t == duration) and t <= d <= 512*t and
                a <= min(512,n+b) and v["breeders"] <= b <= d//2 and
                v["good"]+v["bad"] <= v["gathers"] <= d and v["risk"] <= d and
                (t or not any(v[k] for k in HEADER[5:])), "time or population")
        require(v["deep"] <= v["wide"] <= a and 7*v["wide"] <= v["power"] <= cap*a and
                v["power"] <= v["copied"] <= 2*v["power"] and
                v["oldest"] <= v["largest"] <= cap and v["max_birth"] <= cap and
                v["silent"] <= 2*a and 7*v["silent"] <= v["silent_power"] <= 2*cap*a and
                bool(v["wide"]) == (v["largest"] >= 7) and
                bool(v["deep"]) == (v["oldest"] >= 7), "width or depth")
        require(v["point_changes"] <= v["applied"] <= v["proposals"] <= 2*b and
                v["moved"] <= v["linked"] <= v["additions"] <= v["up_attempts"] and
                v["deletions"] <= v["down_attempts"] and
                v["up_attempts"] + v["down_attempts"] <= 2*b and
                (arm != "blank" or not v["linked"]) and
                (v["moved"] == (v["linked"] if arm in ("move", "six") else 0)), "mutation budget")
        require(v["probes"] == v["favors"] + v["avoids"] + v["same"] and
                v["favors"] + v["avoids"] <= v["different"] <= v["probes"] - v["weak"] and
                v["probes"] <= v["checks"] <= d and v["altered"] <= d and
                (arm != "six" or v["weak"] == v["probes"]) and
                (not v["checks"] if phase in FORKS else not v["altered"]), "decision count")
        data[phase, part] = v
    return data


def build(tmp, alternative=False):
    exe = tmp/"world"
    flags = ["-O2", "-ftrivial-auto-var-init=pattern"] if alternative else ["-O3"]
    subprocess.run(["g++", "-std=c++20", "-fno-strict-aliasing", "-DDUET_UNITS=2",
                    *flags, HERE/"world.cpp", "-o", exe], check=True)
    return exe


def execute(exe, case, solo=False):
    seed, arm = case
    p = subprocess.run([exe], input=f"{seed} {arm} {int(solo)}\n", capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError(f"simulation failed for {case}: {p.stderr[-800:]}")
    rows = list(csv.reader(p.stdout.splitlines()))
    validate(case, rows, solo)
    require(solo or not p.stderr, "unexpected trace")
    return rows, p.stderr


def panel(path, jobs, cases=CASES):
    t = time.monotonic()
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(jobs) as pool:
        exe = build(Path(work))
        with path.open("x", newline="") as out:
            w = csv.writer(out, lineterminator="\n")
            w.writerow(HEADER)
            for i, (rows, _) in enumerate(pool.map(lambda key: execute(exe, key), cases), 1):
                w.writerows(rows)
                out.flush()
                if not i%4 or i == len(cases):
                    print(f"{i}/{len(cases)} in {time.monotonic()-t:.1f}s", flush=True)


def solo(path, index, arm, alternative):
    with tempfile.TemporaryDirectory() as work:
        rows, trace = execute(build(Path(work), alternative), (SEEDS[index],arm), True)
    path.mkdir(parents=True)
    with (path/"panel.csv").open("x", newline="") as out:
        w = csv.writer(out, lineterminator="\n")
        w.writerow(HEADER)
        w.writerows(rows)
    (path/"choices.csv").write_text(trace)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--jobs", type=int, default=2, choices=range(1,17))
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--one", type=int, choices=range(len(SEEDS)), metavar="INDEX")
    group.add_argument("--part", type=int, nargs=2, metavar=("START", "STOP"))
    cli.add_argument("--arm", choices=ARMS)
    cli.add_argument("--alternative", action="store_true")
    args = cli.parse_args()
    if args.one is not None:
        solo(args.out, args.one, args.arm or "move", args.alternative)
    elif args.alternative or args.arm:
        cli.error("--arm and --alternative require --one")
    else:
        start, stop = args.part or (0, len(SEEDS))
        if not 0 <= start < stop <= len(SEEDS):
            cli.error("invalid range")
        panel(args.out, args.jobs, CASES[start*4:stop*4])
