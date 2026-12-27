"""Produce arm summaries, keeping an origin as the sampling unit."""
import argparse
import csv
from pathlib import Path
import numpy as np

if __package__:
    from . import confirm, mechanism, persist
else:
    import confirm, mechanism, persist


def write_csv(path, records):
    with path.open("x", newline="") as out:
        writer = csv.DictWriter(out, list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def panel_tables(panel, out):
    data = confirm.load(panel)
    estimates, signs = [], []
    for polarity in (0, 1, -1):
        for (source, arm), a in data.items():
            keep = a["mapping"] == polarity if polarity else np.ones(confirm.N, dtype=bool)
            alive = a["alive"][keep]
            exact = np.where(a["mapping"] == 1, a["pos"], a["neg"])[keep]
            food, bad = a["good"][keep], a["bad"][keep]
            row = dict(source=source, arm=arm, positive_good=polarity, n=int(keep.sum()),
                       surviving=int(sum(alive > 0)), mean_alive=alive.mean(),
                       mean_births=a["births"][keep].mean(), mean_breeders=a["breeders"][keep].mean(),
                       correct_circuit_share=(exact / np.maximum(1, alive)).mean(),
                       spoiled_fraction_pooled=bad.sum() / max(1, int((food + bad).sum())),
                       total_consumptions=int((food + bad).sum()),
                       mean_net_intake=(a["earned"][keep] - a["lost"][keep]).mean())
            estimates.append(row)
            if arm.endswith("start"):
                signs.append({k: row[k] for k in ("source", "arm", "positive_good", "n")})
                for k in ("lag1", "lag2", "lag3", "cut1", "cut2", "cut3"):
                    signs[-1][k] = a[k][keep].mean() / confirm.DEN
    write_csv(out / "arms.csv", estimates)
    write_csv(out / "probes.csv", signs)
    effects = confirm.effects(data)
    write_csv(out / "directions.csv", [
        dict(effect=name, positive_good=p, mean=x[data["selected", "train"]["mapping"] == p].mean())
        for name, x in effects.items() for p in (1, -1)])
    write_csv(out / "per_origin.csv", [
        {"seed": confirm.seeds(i)[0], **{name: x[i] for name, x in effects.items()}}
        for i in range(confirm.N)])


def controls(path, out):
    with path.open() as f:
        reader = csv.reader(f)
        if next(reader) != mechanism.HEADER:
            raise ValueError("unexpected control columns")
        rows = list(reader)
    order = [case for i in range(mechanism.N) for case in mechanism.cases(i)]
    if len(rows) != len(order) or any(row[:5] != list(map(str, key))
                                     for key, row in zip(order, rows)):
        raise ValueError("wrong control schedule")
    stats = []
    for j, (_, _, blind, cleanup, arm) in enumerate(mechanism.cases(0)):
        values = np.array([list(map(int, row[5:])) for row in rows[j::len(mechanism.cases(0))]])
        stats.append(dict(blind=blind, cleanup=cleanup, arm=arm, n=len(values),
                          surviving=int(sum(values[:, 0] > 0)), mean_births=values[:, 1].mean(),
                          mean_breeders=values[:, 2].mean()))
    write_csv(out / "mechanism_arms.csv", stats)


def rates(path, out):
    rows = persist.load_scan(path)
    stats = []
    for j, (arm, after) in enumerate(persist.SCAN_ORDER):
        window = rows[j::len(persist.SCAN_ORDER)]
        v = {key: np.array([int(r[i]) for r in window])
             for i, key in enumerate(persist.HEADER) if key != "arm"}
        exact = np.where(v["mapping"] == 1, v["pos"], v["neg"])
        stats.append(dict(
            arm=arm, after=after, n=len(window),
            surviving=int(sum(v["alive"] > 0)), at_capacity=int(sum(v["alive"] == 512)),
            mean_breeders=v["breeders"].mean(), mean_births=v["births"].mean(),
            agents=v["alive"].sum(), correct=exact.sum(),
            spoiled_gathers=v["bad"].sum(), total_gathers=(v["good"] + v["bad"]).sum(),
            mean_net_intake=(v["earned"] - v["lost"]).mean()))
    write_csv(out / "rates_summary.csv", stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel_dir", type=Path)
    p.add_argument("mechanism_csv", type=Path)
    p.add_argument("new_output", type=Path)
    p.add_argument("--rates", type=Path, help="independent six-rate panel")
    args = p.parse_args()
    args.new_output.mkdir(exist_ok=False, parents=True)
    panel_tables(args.panel_dir, args.new_output)
    controls(args.mechanism_csv, args.new_output)
    if args.rates:
        rates(args.rates, args.new_output)
