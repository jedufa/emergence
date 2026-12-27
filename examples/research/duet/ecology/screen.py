"""Paired, exploratory resource budgets on the first 16 Duet donor histories."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import subprocess
import sys
import tempfile

if __package__:
    from .. import panel
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import panel

N = 16
ARMS = [(k, 0) for k in ("intact", "ordinary", "compact", "pairs", "squares", "lines", "grid")]
ARMS.extend(("transport", d) for d in (64, 32, 16, 8, 4))
ARMS.extend((k, d) for d in (8, 4) for k in ("noise_a", "noise_b"))
ARMS.extend((f"shuffle{j}", 0) for j in range(1, 6))
TIMES = (90, 180, *range(450, 7201, 450))
COUNTERS = panel.HEADER[10:27]
HEADER = ("seed host a b stage".split() + COUNTERS +
          "horizon elapsed divisor flux native vacant extra waste food food_initial potential "
          "impact_loss growth_loss cap_loss marginal exposure constrained empty harvest".split())


def run(root, jobs):
    root.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        exe = Path(tmp).resolve() / "screen"
        subprocess.run(panel.FLAGS + [Path(__file__).with_name("screen.cpp"), "-o", exe],
                       check=True)

        def one(i):
            data = " ".join(map(str, panel.seeds(i))) + "\n"
            output = subprocess.check_output([exe], input=data, text=True)
            with (root / f"run-{i:02}.csv").open("x") as f:
                f.write(output)

        with ThreadPoolExecutor(jobs) as pool:
            list(pool.map(one, range(N)))


def accounting(r):
    if (r["mutations"] or not 1 <= r["elapsed"] <= r["horizon"]
            or (r["alive"] and r["elapsed"] != r["horizon"])
            or not 0 <= r["alive"] <= 512 or not 0 <= r["breeders"] <= r["births"]
            or r["decisions"] != sum(r[k] for k in ("gg", "gb", "bg", "bb"))
            or r["harvest"] != r["earned"] + r["lost"]
            or r["waste"] != r["decisions"] + r["harvest"] - r["native"] - r["extra"]
            or r["food"] != r["food_initial"] + r["potential"] - r["impact_loss"]
            - r["growth_loss"] - r["cap_loss"] - r["harvest"]
            or not 0 <= r["vacant"] <= r["native"] <= 1024 * r["elapsed"]
            or not 0 <= r["marginal"] <= r["growth_loss"]
            or not 0 <= r["constrained"] <= r["decisions"]
            or not 0 <= r["empty"] <= r["decisions"]
            or (r["flux"] and not r["divisor"]) or (r["extra"] and r["stage"] != "intact")):
        raise ValueError(f"{r['seed']} {r['stage']} invalid accounting")


def check(root, locked):
    data = panel.load(locked)
    sequence = [("hard", 0, 0)] + [(*arm, t) for arm in ARMS for t in TIMES]
    observations = []
    donors = set()
    for i in range(N):
        with (root / f"run-{i:02}.csv").open() as f:
            rows = list(csv.reader(f))
        if len(rows) != len(sequence):
            raise ValueError(f"{i} incomplete ecology screen")
        for (stage, divisor, t), row in zip(sequence, rows):
            if (len(row) != (len(HEADER) if t else len(COUNTERS)+5)
                    or tuple(map(int, row[:4])) != panel.seeds(i) or row[4] != stage):
                raise ValueError(f"{i} unexpected configuration")
            r = {k: v if k == "stage" else int(v) for k, v in zip(HEADER, row)}
            if stage == "hard" or (stage in ("intact", "ordinary") and t == 1800):
                for key in COUNTERS:
                    if r[key] != data[stage][key][i]:
                        raise ValueError(f"{i} {stage} does not match panel field {key}")
            if stage == "hard":
                if r["alive"]:
                    donors.add(r["seed"])
                continue
            if (r["horizon"], r["divisor"]) != (t, divisor):
                raise ValueError(f"{i} wrong sampling time or transport setting")
            accounting(r)
            if t != TIMES[0] and not observations[-1]["alive"]:
                if any(v != observations[-1][k] for k, v in r.items() if k != "horizon"):
                    raise ValueError(f"{i} counters changed after extinction")
            observations.append(r)
    return observations, donors


def summarize(arms, prev):
    def total(k):
        return sum(r[k] for r in arms)

    def gain(k):
        return total(k) - sum(r[k] for r in prev)

    n, d, t = len(arms), total("decisions"), total("elapsed")
    new = sum(r["alive"] > 0 and r["breeders"] > old["breeders"]
              for r, old in zip(arms, prev))
    return dict(n=n, survivors=sum(r["alive"] > 0 for r in arms),
                active_ticks=t/n, alive=total("alive")/n, births=total("births")/n,
                breeders=total("breeders")/n, new_breeders=gain("breeders")/n,
                survivors_with_new_breeders=new, decisions=d,
                live_per_tick=d/t, harvest_per_tick=total("harvest")/t,
                native_per_tick=total("native")/t, vacant_per_tick=total("vacant")/t,
                extra_per_tick=total("extra")/t, flux_per_tick=total("flux")/t,
                waste_per_site=total("waste")/(1024*n), food_per_site=total("food")/(1024*n),
                waste_change_per_tick=(gain("waste")/gain("elapsed") if gain("elapsed") else None),
                marginal_per_tick=total("marginal")/t, exposure_per_decision=total("exposure")/d,
                constrained_per_decision=total("constrained")/d, empty_per_decision=total("empty")/d,
                net_per_decision=(total("earned")-total("lost"))/d)


def late(arms, base, prev):
    # The denominator is all active ticks after 1,800 for the specified subset.
    def gain(k):
        return sum(r[k] - before[k] for r, before in zip(arms, base))

    t = gain("elapsed")
    rates = {k + "_per_tick": gain(k)/t if t else None for k in
             ("decisions", "harvest", "native", "vacant", "extra", "flux", "waste", "breeders")}
    return dict(n=len(arms), active_ticks=t, **rates,
                min_final_new_breeders=min(r["breeders"]-p["breeders"]
                                           for r, p in zip(arms, prev)))


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def score(root, locked):
    rows, donors = check(root, locked)
    write(root / "observations.csv", rows)
    print(f"Matched {3*N} records, {len(donors)} of {N} origins had donors.")
    stats, tail = [], []
    for subset in ("all", "donor"):
        for stage, divisor in ARMS:
            records = [r for r in rows if r["stage"] == stage and r["divisor"] == divisor
                       and (subset == "all" or r["seed"] in donors)]
            prev = [dict(breeders=0, elapsed=0, waste=0) for _ in range(N)]
            for t in TIMES:
                arms = [r for r in records if r["horizon"] == t]
                if arms:
                    stats.append(dict(subset=subset, stage=stage, divisor=divisor,
                                      horizon=t, **summarize(arms, prev)))
                    if t == 1800:
                        base = arms
                    if t == 7200:
                        tail.append(dict(subset=subset, stage=stage, divisor=divisor,
                                         **late(arms, base, prev)))
                prev = arms
    write(root / "summary.csv", stats)
    write(root / "late.csv", tail)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("locked", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--score-only", action="store_true")
    args = p.parse_args()
    if not args.score_only:
        panel.load(args.locked)
        run(args.root, args.jobs)
    score(args.root, args.locked)
