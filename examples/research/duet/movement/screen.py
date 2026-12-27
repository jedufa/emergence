"""Descriptive movement screen on the first 16 existing Duet origins only."""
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
ARMS = [("intact", 0, 0), ("ordinary", 0, 0)]
ARMS.extend(("intercept", 0, d) for d in (-16, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40))
ARMS.extend(("waste", 9, d) for d in (8, 16, 24, 32, 48, 64, 80))
TIMES = (450, 900, 1350, 1800)
HEADER = ("seed host a b feature delta horizon elapsed stage".split() + panel.HEADER[10:27] +
          "attempts moved occupied contested debit attacks exposure penalty stalled "
          "site_waste from_waste to_waste cleaner".split())


def run(root, jobs):
    root.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        binary = Path(tmp).resolve() / "screen"
        subprocess.run(panel.FLAGS + [Path(__file__).with_name("screen.cpp"), "-o", binary],
                       check=True)

        def one(i):
            data = " ".join(map(str, panel.seeds(i))) + "\n"
            output = subprocess.check_output([binary], input=data, text=True)
            with (root / f"run-{i:02}.csv").open("x") as f:
                f.write(output)

        with ThreadPoolExecutor(jobs) as pool:
            list(pool.map(one, range(N)))


def check(root, locked):
    data = panel.load(locked)
    sequence = [("hard", -1, 0, 0)] + [(*arm, t) for arm in ARMS for t in TIMES]
    observations = []
    for i in range(N):
        with (root / f"run-{i:02}.csv").open() as f:
            rows = list(csv.reader(f))
        if len(rows) != len(sequence):
            raise ValueError(f"{i} incomplete movement screen")
        for (stage, feature, delta, t), row in zip(sequence, rows):
            if (len(row) != len(HEADER) or row[8] != stage or
                    tuple(map(int, row[:7])) != (*panel.seeds(i), feature, delta, t)):
                raise ValueError(f"{i} unexpected configuration")
            r = {k: v if k == "stage" else int(v) for k, v in zip(HEADER, row)}
            if stage == "hard" or (stage in ("intact", "ordinary") and t == 1800):
                for key in panel.HEADER[10:27]:
                    if r[key] != data[stage][key][i]:
                        raise ValueError(f"{i} {stage} does not match panel field {key}")
            if stage != "hard":
                gathers = sum(r[k] for k in ("ggg", "ggb", "gbg", "gbb"))
                if (r["mutations"] or r["elapsed"] > t or (r["alive"] and r["elapsed"] != t)
                        or r["attempts"] != r["moved"] + r["occupied"] + r["contested"]
                        or r["cleaner"] > r["moved"] or r["debit"] < r["attempts"]
                        or r["attempts"] + r["attacks"] + gathers > r["decisions"]
                        or not 0 <= r["stalled"] <= r["penalty"] <= r["decisions"]):
                    raise ValueError(f"{i} {stage} inconsistent movement counters")
            observations.append(r)
    return observations


def ratio(a, b):
    return a / b if b else None


def summarize(arms, base, prev):
    def total(k):
        return sum(r[k] for r in arms)

    diff = [x["breeders"] - y["breeders"] for x, y in zip(arms, base)]
    n, d, m, a = len(arms), total("decisions"), total("moved"), total("attempts")
    return dict(n=n, survivors=sum(r["alive"] > 0 for r in arms),
                active_ticks=total("elapsed") / n, alive=total("alive") / n,
                births=total("births") / n, breeders=total("breeders") / n,
                gained_in_window=(total("breeders") - sum(v["breeders"] for v in prev)) / n,
                breeder_delta=sum(diff) / n, wins=sum(v > 0 for v in diff),
                losses=sum(v < 0 for v in diff), decisions=d,
                attempts_per_decision=ratio(a, d), moves_per_decision=ratio(m, d),
                success_per_attempt=ratio(m, a), occupied_per_attempt=ratio(total("occupied"), a),
                cleaner_per_move=ratio(total("cleaner"), m),
                waste_reduction_per_move=ratio(total("from_waste") - total("to_waste"), m),
                exposure_per_decision=ratio(total("exposure"), d),
                penalty_per_decision=ratio(total("penalty"), d),
                stalled_per_decision=ratio(total("stalled"), d),
                waste_per_site_tick=ratio(total("site_waste"), 1024 * total("elapsed")),
                move_cost_per_decision=ratio(total("debit"), d),
                net_intake_per_decision=ratio(total("earned") - total("lost"), d),
                bad_per_nonempty=ratio(total("bad"), total("bad") + total("good")))


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def score(root, locked):
    rows = check(root, locked)
    write(root / "observations.csv", rows)
    print(f"Matched {3*N} donor and transfer records against the locked panel.")
    eligible = {r["seed"] for r in rows if r["stage"] == "hard" and r["alive"]}
    print(f"{len(eligible)} of {N} origins had donors.")
    stats = []
    for subset in ("all", "donor"):
        for t in TIMES:
            def select(stage, delta, time):
                return [r for r in rows if r["stage"] == stage and r["horizon"] == time
                        and r["delta"] == delta and (subset == "all" or r["seed"] in eligible)]
            base = select("ordinary", 0, t)
            for stage, feature, delta in ARMS:
                chosen, prev = select(stage, delta, t), select(stage, delta, t - 450)
                if chosen:
                    stats.append(dict(subset=subset, stage=stage, feature=feature,
                                      delta=delta, horizon=t, **summarize(chosen, base, prev)))
    write(root / "summary.csv", stats)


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
