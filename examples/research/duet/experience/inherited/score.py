"""Independently verify the inheritance, counts and unchanged bias controls."""
import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
import sys

if __package__:
    from .study import EVENTS, WINDOWS, GAINS, KEYS, RATES
else:
    from study import EVENTS, WINDOWS, GAINS, KEYS, RATES

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "crosscheck"))
from test_diploid_oracle import MASK, draws, rotate
sys.path.pop(0)

SKIP = "rate nondefault checks probes different favors avoids same weak".split()
ENDPOINTS = ("any_birth", "grandchild", "third_generation", "survived")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def tick_key(seed, tick):
    # W32 epoch 3, world 1, high words zero. Ticks start at 0 in the kernel.
    a = seed ^ rotate(1, 13) ^ rotate(tick, 3) ^ 0x9e3779b9 ^ 3
    b = rotate(seed, 11) ^ rotate(1, 19) ^ rotate(tick, 9) ^ 0xbb67ae85
    a = (a + rotate(b, 15)) & MASK
    b ^= rotate(a, 21)
    return (a + rotate(b, 9)) & MASK, b


def load(file, header):
    with file.open(newline="") as stream:
        r = csv.reader(stream)
        require(next(r, None) == header, f"{file} header")
        for row in r:
            require(len(row) == len(header), f"{file} row width")
            yield dict(zip(header, map(int, row)))


def baselines(file):
    fields = [k for k in WINDOWS if k not in SKIP]
    with file.open(newline="") as stream:
        rows = csv.DictReader(stream)
        return [{k: int(r[k]) for k in fields} for r in rows if
                (r["constant"], r["phase"], r["part"], r["start"]) == ("32", "source", "1", "0")]


def analyze(row, events, mark=None):
    """Trace gain and descent by immutable UID, independently of slot reuse."""
    seed, rate = row["seed"], row["rate"]
    require(0 < row["ticks"] <= 2400 and 0 <= row["nondefault"] <= row["active"] <= 512
            and (not row["active"] or row["ticks"] == 2400), "window limits")
    require(row["born"] == row["births"] == len(events), "birth count")
    parents, edited, copied = set(), set(), set()
    depth, born, gains = [0]*257, [0]*257, [32]*257
    first = redraws = 0
    for i, e in enumerate(events, 257):
        a, b = e["a"], e["b"]
        tick, gain = e["tick"], e["gain"]
        require((e["seed"], e["rate"], e["child"]) == (seed, rate, i), "event identity")
        require(0 < a < i and 0 < b < i and a != b and born[-1] <= tick <= row["ticks"]
                and tick > max(born[a], born[b]), "noncausal birth")
        x, y, z, _ = draws(tick_key(seed, tick-1), 0x71d131, i)
        donor, roll, proposal = (a, b)[x & 1], y % 1024, GAINS[z % 8]
        require((donor, roll, proposal) == (e["donor"], e["roll"], e["proposal"]), "draw mismatch")
        if rate == -1:
            expected = mark["gain"] if mark and i == mark["child"] else 32
        else:
            changed = roll < rate
            redraws += changed
            expected = proposal if changed else gains[donor]
            if expected != gains[donor]:
                edited.add(i)
            elif not changed and expected != 32:
                copied.add(i)
        require(gain == expected, "gain inheritance mismatch")
        parents.update(j for j in (a, b) if j > 256)
        depth.append(1+max(depth[a], depth[b]))
        gains.append(gain)
        born.append(tick)
        if depth[-1] >= 2 and not first:
            first = tick
    require(len(parents) == row["breeders"] and max(depth) == row["generations"], "parent counts")
    require(first == row["first_descendant"] and row["first_birth"] == (born[257] if events else 0),
            "first birth times")
    info = dict(seed=seed, rate=rate, any_birth=int(bool(events)), grandchild=int(bool(first)),
                third_generation=int(max(depth) >= 3), survived=int(row["active"] > 0),
                births=len(events), breeders=len(parents),
                initial_pair=sum({e["a"], e["b"]} == {3, 4} for e in events),
                mixed=sum((e["a"] > 256) != (e["b"] > 256) for e in events),
                two_descendants=sum(min(e["a"], e["b"]) > 256 for e in events),
                redraws=redraws, edits=len(edited),
                edited_parents=len(edited & parents), copies=len(copied),
                copy_parents=len(copied & parents), nondefault_births=sum(g != 32 for g in gains),
                nondefault_parents=sum(gains[p] != 32 for p in parents),
                target=mark["child"] if mark else 0,
                target_parent=int(bool(mark) and mark["child"] in parents))
    parent_gains = Counter(gains[p] for p in parents)
    return info, (Counter(gains[257:]), parent_gains, Counter(gains[j] for j in copied))


def same_prefix(control, branch, departure):
    def before(events):
        return [tuple(e[k] for k in EVENTS if k not in ("rate", "gain")) for e in events
                if departure is None or e["tick"] <= departure["tick"]]
    require(before(control) == before(branch), "trajectory diverged before first departure")


def review(folder, baseline=None, keys=KEYS):
    controls = baselines(baseline) if baseline else None
    if controls is not None:
        require([r["seed"] for r in controls] == keys, "wrong control origins")
    events = defaultdict(list)
    for e in load(folder/"births.csv", EVENTS):
        events[e["seed"], e["rate"]].append(e)
    windows = load(folder/"windows.csv", WINDOWS)
    results, counts = [], {r: [Counter() for _ in range(3)] for r in RATES}
    for i, seed in enumerate(keys):
        high = events[seed, 512]
        first = next((e for e in high if e["gain"] != 32), None)
        base = events[seed, 0]
        for rate in RATES:
            if rate == -1 and first is None:
                # The single-child recipe targets nobody here. Reuse unchanged run.
                window = dict(control, rate=-1)
                births = [dict(e, rate=-1) for e in base]
            else:
                window = next(windows, None)
                require(window and (window["seed"], window["rate"]) == (seed, rate), "window identity")
                births = events.pop((seed, rate), [])
            target = first if rate == -1 else None
            info, counters = analyze(window, births, target)
            if rate == 0:
                control = window
                if controls is not None:
                    require(all(window[k] == val for k, val in controls[i].items()), "control mismatch")
            else:
                mark = next((e for e in births if e["gain"] != 32), None)
                same_prefix(base, births, mark)
                if rate == -1:
                    require(mark == (dict(first, rate=-1) if first else None), "single target mismatch")
                if not mark:
                    require(window == dict(control, rate=rate), "null intervention mismatch")
            results.append(info)
            for total, counter in zip(counts[rate], counters):
                total.update(counter)
    require(not events and next(windows, None) is None, "unexpected trailing data")
    return results, counts


def summaries(results, counts):
    effects, gains = [], []
    for rate, (born, bred, copied) in counts.items():
        for gain in GAINS:
            gains.append(dict(rate=rate, gain=gain, births=born[gain], breeders=bred[gain], copies=copied[gain]))
        if rate == 0:
            continue
        control = [r for r in results if r["rate"] == 0]
        arm = [r for r in results if r["rate"] == rate]
        for name in ENDPOINTS:
            diffs = [a[name]-b[name] for a, b in zip(arm, control)]
            effects.append(dict(rate=rate, outcome=name, n=len(diffs),
                                count=sum(a[name] for a in arm), baseline=sum(b[name] for b in control),
                                wins=diffs.count(1), ties=diffs.count(0), losses=diffs.count(-1)))
    return effects, gains


def save(file, rows, check=False):
    if check:
        with file.open(newline="") as stream:
            require(list(csv.DictReader(stream)) == [{k: str(v) for k, v in r.items()} for r in rows],
                    f"different {file}")
    else:
        with file.open("x", newline="") as stream:
            writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--bias", type=Path, help="cross-check first windows against the existing gain panel")
    cli.add_argument("--check", action="store_true", help="compare saved summaries instead of writing new ones")
    args = cli.parse_args()
    origins, counts = review(args.folder, args.bias)
    effects, gains = summaries(origins, counts)
    for name, rows in [("origins", origins), ("effects", effects), ("gains", gains)]:
        save(args.folder/(name+".csv"), rows, args.check)
    print("All origins verified." if args.bias else "Internal checks only. Use --bias to compare the archived controls.")
