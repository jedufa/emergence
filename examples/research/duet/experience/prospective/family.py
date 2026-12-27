"""Replay a selected child and all four unmutated parental combinations."""
import argparse
import csv
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0, str(HERE.parents[4]))
from examples.research.duet.experience.prospective import assembly, study


def choose(replays):
    for seed, _, _, case in replays:
        if case is not None and case["tick"] <= 57600:
            return seed, case
    return None


def replay(path, seed, case):
    with tempfile.TemporaryDirectory() as work, path.open("x") as f:
        exe = Path(work)/"family"
        subprocess.run(["g++", "-std=c++20", "-fno-strict-aliasing", "-O3",
                        "-DDUET_UNITS=2", HERE/"family.cpp", "-o", exe], check=True)
        args = [seed, case["born_child"], case["born_step"], case["tick"]]
        subprocess.run([exe], input=" ".join(map(str, args))+"\n", text=True, stdout=f, check=True)


def validate(path, case, reference):
    origin = {k: case["born_"+k] for k in assembly.EVENT}
    actual = assembly.draw_index(origin)
    step, target = origin["step"], case["tick"]
    whole = (step-1)//2400
    windows, choices, outcomes = {}, {i: [] for i in range(4)}, {}
    battery, strands, assays, history = {}, {}, {}, None
    with path.open(newline="") as stream:
        for record in csv.reader(stream):
            tag, *items = record
            r = list(map(int, items))
            if tag == "window":
                i, part, *counts = r
                if ((i, part) in windows or len(counts) != len(study.OUTPUT.split())
                        or part not in range(1, 29) or i not in ([-1] if part <= whole else range(4))):
                    raise ValueError("invalid or duplicate family window")
                windows[i, part] = dict(zip(study.OUTPUT.split(), counts))
            elif tag == "choice":
                i, tick, site, before, action, intake, end = r
                if not (i in choices and tick == step+1+len(choices[i]) and tick <= 72000
                        and 0 <= site < 1024 and 0 <= action < 7 and (action == 5 or not intake)
                        and before == (choices[i][-1][-1] if choices[i] else 30)
                        and before > 0 and end >= 0):
                    raise ValueError("inconsistent action or energy sequence")
                choices[i].append(r[1:])
            elif tag == "outcome":
                i, chosen, children, elapsed, active = r
                if i not in choices or i in outcomes or chosen != actual or children < 0:
                    raise ValueError("wrong pairing or outcome")
                outcomes[i] = children, elapsed, active
            elif tag == "battery":
                i, score = r
                keys = assembly.EVENT[-4:]+["parent_a", "parent_b"]
                if i in battery or not 0 <= i < 6 or score != origin[keys[i]]:
                    raise ValueError("newborn scores differ")
                battery[i] = score
            elif tag == "strand":
                side, pid, copy, width, *bases = r
                if not (side in (0, 1) and copy in (0, 1) and (side, copy) not in strands
                        and pid == (origin["pa"], origin["pb"])[side] and 0 <= width <= 6
                        and len(bases) == width*(width+9) and all(-3 <= val <= 3 for val in bases)):
                    raise ValueError("invalid parental strand")
                strands[side, copy] = width, bases
            elif tag == "history":
                if history or not (len(r) == min(target-step-1, 6)
                                   and r[-1] == case["balance"] and r[-2]+case["harvest"]-1 == r[-1]):
                    raise ValueError("history differs from the observed probe")
                history = r
            elif tag == "assay":
                i, sign, prior, latest, rest, gather, action, *state = r
                if not (0 <= i < 6 and sign in (-1, 1) and (i, sign) not in assays
                        and latest == case["balance"] and prior == latest+1-sign*abs(case["harvest"])
                        and action == case[("gain" if sign == 1 else "loss")+str(i)]
                        and all(abs(v) <= 1023 for v in state)):
                    raise ValueError("local action differs from the observed probe")
                assays[i, sign] = (state, rest, gather)
            else:
                raise ValueError("unknown family record")
    if not (len(battery) == 6 and history and len(assays) == 12 and len(strands) == len(outcomes) == 4
            and len(windows) == whole+4*(28-whole)):
        raise ValueError("incomplete family evidence")
    obs = choices[actual][target-step-1]
    observed_sign = "gain" if case["harvest"] > 0 else "loss"
    if (obs[1:4] != [case["site"], case["balance"], case[observed_sign+str(actual)]]
            or choices[actual][target-step-2][4] != case["harvest"]):
        raise ValueError("kernel action does not match the sampled decision")
    for (i, part), window in windows.items():
        if i in (-1, actual) and any(value != reference[part-1][k] for k, value in window.items()):
            raise ValueError("selected trajectory failed to reproduce")
    for (i, sign), expected in assays.items():
        readings = history[:-2]+[case["balance"]+1-sign*abs(case["harvest"]), case["balance"]]
        if circuit(strands, i, readings) != expected:
            raise ValueError("independent circuit calculation differs")
    rows = []
    for i, (children, elapsed, active) in sorted(outcomes.items()):
        trajectory = [windows[-1 if part <= whole else i, part] for part in range(1, 29)]
        if (sum(w["ticks"] for w in trajectory) != elapsed or trajectory[-1]["active"] != active
                or not choices[i] or (choices[i][-1][-1] and choices[i][-1][0] != 72000)):
            raise ValueError("truncated choices or inconsistent endpoint")
        delta = next((a[0] for a, b in zip(choices[actual], choices[i]) if a[3] != b[3]), 0)
        rows.append(dict(draw=i, observed=int(i == actual), score=battery[i], decisions=len(choices[i]),
                         first_action_difference=delta, children=children, mild=trajectory[23]["active"],
                         final=active, end=elapsed))
    return rows


def circuit(strands, index, history):
    # Independent reading of the variable chromosome layout from the raw
    # parental alleles. This check covers the internal state and motor
    # offsets. Native scores and ties still come from the reference engine.
    pair = ((0, index//2), (1, index%2)) if index < 4 else ((index-4, 0), (index-4, 1))
    width = max(strands[k][0] for k in pair)

    def read(address):
        return sum(strands[k][1][address] for k in pair if address < len(strands[k][1]))

    def sgn(v):
        return int(v > 0)-int(v < 0)

    units = [i*(i+9) for i in range(width)]
    h = [0]*width
    for value in history:
        previous = h.copy()
        for i, base in enumerate(units):
            v = sgn(read(base))*value+sum(sgn(read(base+9+2*j))*previous[j] for j in range(i))
            h[i] = min(1023, max(-1023, v))

    def offset(action):
        return 96*sum(sgn(v)*read(base+2+action) for v, base in zip(h, units))

    return h, offset(0), offset(5)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("panel", type=Path)
    cli.add_argument("assembly", type=Path)
    cli.add_argument("trace", type=Path)
    cli.add_argument("--read", action="store_true")
    args = cli.parse_args()
    panel = list(study.decode(args.panel))
    selected = choose(assembly.decode(args.assembly, panel))
    if selected is None:
        sys.exit("No pre-shock case met the fixed rule.")
    seed, case = selected
    print(seed, case["born_child"], case["born_step"], case["tick"], file=sys.stderr)
    if not args.read:
        replay(args.trace, seed, case)
    results = validate(args.trace, case, dict(panel)[seed]["intact"])
    writer = csv.DictWriter(sys.stdout, results[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(results)
