"""Single-origin sensitivity to one or two copies of each transmitted strand."""
import argparse
import csv
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[4]))
from examples.research.duet.experience.prospective import study, assembly, family


def run(path):
    with tempfile.TemporaryDirectory() as work, path.open("x") as f:
        exe = Path(work)/"dose"
        subprocess.run(["g++", "-std=c++20", "-fno-strict-aliasing", "-O3",
                        "-DDUET_UNITS=2", HERE/"dosage.cpp", "-o", exe], check=True)
        subprocess.run([exe], stdout=f, check=True)


def validate(path, panel, replays):
    seed, case = family.choose(replays)
    if seed != 3670000003:
        raise ValueError("the designated dosage origin has changed")
    baseline = dict(panel)[seed]["intact"]
    observed = next(d for k, d, _, _ in replays if k == seed)
    probes = []
    windows = in_window = 0
    last = 0
    seen = set()
    with Path(path).open(newline="") as stream:
        for record in csv.reader(stream):
            tag, *items = record
            r = list(map(int, items))
            if tag == "window":
                part, n, *values = r
                if (windows >= 28 or part != windows+1 or in_window != n
                        or n != observed[windows]["unique"]["both"]
                        or values != [baseline[windows][k] for k in study.OUTPUT.split()]):
                    raise ValueError("dosage trajectory changed")
                windows += 1
                in_window = 0
            elif tag == "probe":
                tick, uid, site, balance, selected, a, b, differences = r[:8]
                scores, gain, loss = r[8:12], r[12:22], r[22:]
                v = baseline[windows]
                if not (len(r) == 32 and 0 <= selected < 4 and 0 <= min(a, b) <= max(a, b) <= 6
                        and 0 <= differences <= min(a, b)*(min(a, b)+9)
                        and v["start"] < tick <= v["start"]+v["ticks"]
                        and tick >= last and (tick-1) % 19 == 7 and (tick, uid) not in seen
                        and all(abs(x) <= 6 for x in scores) and all(0 <= x < 7 for x in gain+loss)):
                    raise ValueError("invalid dosage probe")
                switches = [x == 5 and y != 5 for x, y in zip(gain, loss)]
                if switches[:6] != [i == selected for i in range(6)]:
                    raise ValueError("missing parental contrast")
                if not probes and ((uid, tick, site, balance) !=
                                   (case["born_child"], case["tick"], case["site"], case["balance"])
                                   or gain[:6] != [case["gain"+str(i)] for i in range(6)]
                                   or loss[:6] != [case["loss"+str(i)] for i in range(6)]):
                    raise ValueError("first observation disagrees")
                in_window += 1
                last = tick
                seen.add((tick, uid))
                probes.append((uid, scores, switches[6:]))
            else:
                raise ValueError("unknown dosage record")
    if len(probes) != 47 or windows != 28 or in_window:
        raise ValueError("incomplete dosage records")
    return {"probes": len(probes), "individuals": len({u for u, _, _ in probes}),
            "double_switches": sum(any(s[:2]) for _, _, s in probes),
            "single_switches": sum(any(s[2:]) for _, _, s in probes),
            "unique_here": sum(not any(s) for _, _, s in probes),
            "unique_both": sum(not any(s) and max(b) <= 0 for _, b, s in probes)}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("panel", type=Path)
    cli.add_argument("assembly", type=Path)
    cli.add_argument("trace", type=Path)
    cli.add_argument("--read", action="store_true")
    args = cli.parse_args()
    panel = list(study.decode(args.panel))
    replays = list(assembly.decode(args.assembly, panel))
    if not args.read:
        run(args.trace)
    print(validate(args.trace, panel, replays))
