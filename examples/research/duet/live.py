"""Audit realized decision contexts of the sequential Duet panel. CPU only."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import subprocess
import tempfile

import numpy as np

if __package__:
    from . import panel
else:
    import panel

BINS = ("all", "below32", "32to60", "above60")
AUDIT = ("kind seed band sampled newborn moved eligible joint realized consumed "
         "seen passed gg gb bg bb").split()
STAGES = ("warm", "first", "early_probe", "add", "rise", "hard", "late_probe", "intact")


def run(root, jobs):
    root.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        binary = Path(tmp).resolve() / "live"
        subprocess.run(panel.FLAGS + [Path(__file__).with_name("live.cpp"), "-o", binary],
                       check=True)

        def one(i):
            data = " ".join(map(str, panel.seeds(i))) + "\n"
            return subprocess.check_output([binary], input=data, text=True)

        with (root / "replay.csv").open("x") as f, ThreadPoolExecutor(jobs) as pool:
            for result in pool.map(one, range(panel.N)):
                f.write(result)
                f.flush()


def checked_records(path, root):
    """Match every field in each repeated stage, then check the audit accounting."""
    data = panel.load(path)
    with path.open() as f:
        next(f)
        original = {(r[0], r[9]): r for r in csv.reader(f)}
    with (root / "replay.csv").open() as f:
        rows = list(csv.reader(f))
    size = len(STAGES) + len(BINS)
    if len(rows) != size * panel.N:
        raise ValueError("incomplete replay")
    result = []
    for i in range(panel.N):
        seed = str(panel.seeds(i)[0])
        chunk = rows[i * size:(i + 1) * size]
        for stage, observed in zip(STAGES, chunk):
            if observed != original[seed, stage]:
                raise ValueError(f"{seed} differs from locked {stage}")
        bins = {}
        for band, observed in zip(BINS, chunk[len(STAGES):]):
            if len(observed) != len(AUDIT) or observed[:3] != ["audit", seed, band]:
                raise ValueError(f"{seed} missing {band}")
            z = dict(zip(AUDIT[3:], map(int, observed[3:])))
            if (min(z.values()) < 0 or z["sampled"] != z["newborn"] + z["moved"] + z["eligible"]
                    or not z["consumed"] <= z["realized"] <= z["joint"] <= z["gg"] <= z["eligible"]
                    or z["joint"] + max(z["gb"], z["bg"], z["bb"]) > z["eligible"]
                    or not z["passed"] <= z["seen"] <= z["eligible"]
                    or z["passed"] > z["joint"]):
                raise ValueError(f"{seed} impossible {band} counts")
            bins[band] = z
        for key in AUDIT[3:]:
            if key not in ("seen", "passed"):  # A uid can occur in more than one energy band.
                if bins["all"][key] != sum(bins[b][key] for b in BINS[1:]):
                    raise ValueError(f"{seed} inconsistent bands in {key}")
        intact = {k: int(v[i]) for k, v in data["intact"].items()}
        if (bins["all"]["sampled"] > min(58 * 512, intact["decisions"])
                or bins["all"]["consumed"] > intact["good"]):
            raise ValueError(f"{seed} sampled counts exceed full trajectory")
        result.append((intact, int(data["hard"]["alive"][i]), bins))
    return result


def ratio(a, b):
    return a / b if b else None


def summarize(records, group, band):
    counts = [b[band] for _, _, b in records]
    totals = {k: sum(c[k] for c in counts) for k in AUDIT[3:]}
    # Origins get equal weight. A zero denominator contributes zero, and its
    # frequency is visible directly in origins_eligible and origins_sampled.
    def mean_share(k):
        return sum(ratio(c["joint"], c[k]) or 0 for c in counts) / len(counts)

    return dict(group=group, band=band, origins=len(records),
                origins_sampled=sum(c["sampled"] > 0 for c in counts),
                origins_eligible=sum(c["eligible"] > 0 for c in counts),
                origins_joint=sum(c["joint"] > 0 for c in counts), **totals,
                coverage=ratio(totals["eligible"], totals["sampled"]),
                pooled_eligible=ratio(totals["joint"], totals["eligible"]),
                pooled_sampled=ratio(totals["joint"], totals["sampled"]),
                mean_eligible=mean_share("eligible"), mean_sampled=mean_share("sampled"))


def factual(records, group):
    def total(k):
        return sum(r[k] for r, _, _ in records)

    n = total("decisions")
    rates = {f"gather_given_{k}": ratio(total("g" + k), total(k)) for k in ("gg", "gb", "bg", "bb")}
    gathers = sum(total(k) for k in ("ggg", "ggb", "gbg", "gbb"))
    return dict(group=group, origins=len(records), decisions=n, gathers=gathers,
                good=total("good"), bad=total("bad"), earned=total("earned"), lost=total("lost"),
                gather_rate=ratio(gathers, n), good_rate=ratio(total("good"), n),
                bad_rate=ratio(total("bad"), n), **rates)


def intervals(records):
    """Descriptive pointwise intervals. Resample whole origins with all their decisions."""
    rng = np.random.default_rng(823000019)
    n = len(records)
    resamples = rng.integers(0, n, size=(20000, n))
    rows = []
    for band in BINS:
        def column(name):
            return np.array([bins[band][name] for _, _, bins in records], dtype=float)

        joint = column("joint")
        for key in ("eligible", "sampled"):
            denominator = column(key)
            share = np.divide(joint, denominator, out=np.zeros(n), where=denominator > 0)
            means = share[resamples].mean(axis=1)
            totals = denominator[resamples].sum(axis=1)
            if np.any(totals == 0):
                raise ValueError(f"{band} has a bootstrap draw with no {key} decisions")
            pooled = joint[resamples].sum(axis=1) / totals
            for kind, point, values in (("mean", share.mean(), means),
                                        ("pooled", joint.sum() / denominator.sum(), pooled)):
                lo, hi = np.quantile(values, [0.025, 0.975])
                rows.append(dict(band=band, statistic=f"{kind}_{key}", estimate=point,
                                 lower95=lo, upper95=hi))
    return rows


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def score(path, root):
    records = checked_records(path, root)
    groups = {"all": records,
              "donor": [r for r in records if r[1]],
              "missing": [r for r in records if not r[1]],
              "survived": [r for r in records if r[0]["alive"]],
              "extinct": [r for r in records if not r[0]["alive"]]}
    for signs in ("++", "+-", "-+", "--"):
        groups[signs] = [r for r in records
                         if "".join("+" if r[0][k] > 0 else "-" for k in ("a", "b")) == signs]
    summary = [summarize(rows, group, band) for group, rows in groups.items() if rows for band in BINS]
    write(root / "summary.csv", summary)
    write(root / "intervals.csv", intervals(records))
    write(root / "factual.csv", [factual(rows, group) for group, rows in groups.items() if rows])
    write(root / "origins.csv", [
        dict(seed=r["seed"], host=r["host"], a=r["a"], b=r["b"], donor_alive=donor,
             recipient_alive=r["alive"], band=band, **bins[band])
        for r, donor, bins in records for band in BINS])
    print(f"Matched {len(records)*len(STAGES)} full records across {len(records)} origins.")
    for row in summary[:len(BINS)]:
        print(f"{row['band']} joint {row['joint']:,} / eligible {row['eligible']:,} "
              f"/ sampled {row['sampled']:,}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", type=Path, help="complete prospective panel CSV")
    p.add_argument("output", type=Path, help="directory for replay.csv and derived tables")
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--score-only", action="store_true")
    args = p.parse_args()
    if not args.score_only:
        panel.load(args.panel)
        run(args.output, args.jobs)
    score(args.panel, args.output)
