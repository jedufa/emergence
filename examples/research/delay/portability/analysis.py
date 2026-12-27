"""Estimate donor portability and sensitivity to the host and founder draw."""
import argparse
import csv
from pathlib import Path

import numpy as np

if __package__:
    from . import experiment as ex
else:
    import experiment as ex


def load(root, data):
    with (root / "recipients.csv").open() as f:
        reader = csv.reader(f)
        if next(reader) != ex.HEADER:
            raise ValueError("unexpected recipient header")
        rows = list(reader)
    n = ex.confirm.N
    size = len(ex.cells(0)) * len(ex.STOPS)
    if len(rows) != n * size:
        raise ValueError("wrong recipient row count")
    for i in range(n):
        block = rows[i * size:(i + 1) * size]
        ex.validate(i, ex.cells(i), block, data)
        starts = [block[j][6:] for j in range(0, size, len(ex.STOPS))]
        if not (starts[1] == starts[5] == starts[6]):
            raise ValueError("mismatched branches")
        if starts[1][-2:] != starts[3][-2:] or starts[2][-2:] != starts[4][-2:]:
            raise ValueError("different initial circuit counts for a fixed draw")
    arr = np.array([r[6:] for r in rows], dtype=int).reshape(n, -1, len(ex.STOPS), len(ex.HEADER) - 6)
    return {k: arr[:, :, :, j] for j, k in enumerate(ex.HEADER[6:])}


def midrank(x):
    """Twice a midrank, with a common constant removed."""
    ordered = np.sort(x)
    return np.searchsorted(ordered, x) + np.searchsorted(ordered, x, side="right")


def predictors(data, genomes, live):
    donor = data["selected", "intact"]
    probe = data["selected", "late_start"]
    census = [g for g in genomes if len(g)]
    exact = np.array([np.mean(g[:, 0] == 1) for g in census])
    harvest = (donor["earned"] - donor["lost"])[live]
    lag2 = probe["lag2"][live] / ex.confirm.DEN
    adjacent = np.maximum(abs(probe["lag1"]), abs(probe["lag3"]))[live] / ex.confirm.DEN
    scores = {
        "joint": midrank(exact) + midrank(harvest),
        "strict": exact,
        "net": harvest,
        "breeders": donor["breeders"][live],
        "lag2": lag2,
        "specificity": lag2 - adjacent,
    }
    # Additional retrospective comparisons. Neither the frozen predictors
    # nor the fresh host protocol depend on these descriptive rankings.
    genes = [g[:, 1:21] + g[:, 21:] for g in census]
    for label, cols in (("input", [0, 1]), ("self", [2, 5]), ("cross", [3, 4]),
                        ("rest", [6, 7]), ("gather", [16, 17])):
        scores[label] = np.array([abs(g[:, cols]).sum(1).mean() for g in genes])
    scores["heterozygous"] = np.array([np.mean(g[:, 1:21] != g[:, 21:]) for g in census])
    return scores


def auc(score, rates, weights=None):
    """Compare two distinct donor origins, averaging over their recipient cells."""
    rates = np.asarray(rates, dtype=float)
    score = np.asarray(score)
    # Omit within-origin pairs even when bootstrap multiplicity exceeds one.
    pairs = rates[:, None] * (1 - rates)
    np.fill_diagonal(pairs, 0)
    wins = (score[:, None] > score) + 0.5 * (score[:, None] == score)

    def total(matrix):
        if weights is None:
            return matrix.sum()
        return np.einsum("bi,bi->b", weights @ matrix, weights)

    denom = total(pairs)
    if np.any(denom == 0):
        raise ValueError("no informative pairs")
    return total(pairs * wins) / denom


def flips(cells):
    """Per donor, fraction of discordances after changing one factor at a time."""
    aa, ab, ba, bb = cells.T
    return (np.mean([aa != ba, ab != bb], axis=0),
            np.mean([aa != ab, ba != bb], axis=0))


def family(scores, ends, live, draws=20000):
    rng = np.random.default_rng(81273)
    panel = ends[live, 1:5]
    rates = panel.mean(axis=1)
    host, draw = flips(panel)
    n = len(panel)
    idx = rng.integers(0, n, size=(draws, n))
    weights = np.array([np.bincount(r, minlength=n) for r in idx], dtype=float)
    joint = auc(scores["joint"], rates)
    boot = auc(scores["joint"], rates, weights)
    yield "joint AUC", joint, boot
    yield ("joint minus strict AUC", joint - auc(scores["strict"], rates),
           boot - auc(scores["strict"], rates, weights))
    yield "host minus draw flips", (host - draw).mean(), (host - draw)[idx].mean(axis=1)
    idx = rng.integers(0, len(ends), size=(draws, len(ends)))
    for j, name in [(5, "fourth"), (6, "frozen")]:
        difference = ends[:, j].astype(int) - ends[:, 1].astype(int)
        yield f"{name} minus ordinary", difference.mean(), difference[idx].mean(axis=1)


def report(data, genomes, x):
    live = data["selected", "intact"]["alive"] > 0
    if live.sum() != 125:
        raise ValueError("unexpected number of living donors")
    scores = predictors(data, genomes, live)
    ends = x["alive"][:, :, -1] > 0
    old = ends[live, 0]
    panel = ends[live, 1:5]
    rates = panel.mean(axis=1)
    print("Donors", len(live), "living", live.sum(), "ordinary successes", panel.sum())
    print("By original outcome, distribution of 0 to 4 establishments")
    for y in (False, True):
        group = panel[old == y]
        print(int(y), np.bincount(group.sum(axis=1), minlength=5), f"{group.mean():.5f}")
    print("Score           original AUC   fresh AUC")
    for name, score in scores.items():
        print(f"{name:16s} {auc(score, old):.5f}        {auc(score, rates):.5f}")
    for name in ["joint", "strict", "net", "lag2", "specificity"]:
        idx = np.argsort(scores[name], kind="stable")
        print(name, "fifths (ascending, ties by index)", [int(g.sum()) for g in np.split(panel[idx], 5)])
    host, draw = flips(panel)
    print("Host and draw flips", host.mean(), draw.mean())
    for col, (_, _, arm) in enumerate(ex.cells(0)):
        result, ref = ends[:, col], ends[:, 1]
        print(f"{arm:9s} {col} alive {result.sum():3d} gained {(result & ~ref).sum():2d} "
              f"lost {(~result & ref).sum():2d} mean breeders {x['breeders'][:, col, -1].mean():.3f}")
    print("Family bounds")
    for name, value, boot in family(scores, ends, live):
        low, high = np.quantile(boot, [.005, .995])
        print(f"{name:23s} {value: .6f} [{low: .6f}, {high: .6f}]")
    mapping = np.array([ex.confirm.seeds(i)[2] for i in range(len(live))])
    correct = np.where(mapping[:, None, None] == 1, x["pos"], x["neg"])
    for sign in (-1, 1):
        take = mapping[live] == sign
        print("Mapping", sign, "strict AUC", auc(scores["strict"][take], rates[take]))
    print("Living donors only. Site observations pooled over living recipients.")
    print("tick survivors at_capacity mean_alive strict_fraction food_per_site waste_per_site empty_share")
    for arm, cols in [("all ordinary", slice(1, 5)), ("first ordinary", 1), ("fourth", 5)]:
        print(arm)
        for t, stop in enumerate(ex.STOPS):
            population = x["alive"][live, cols, t]
            fields = (correct, x["food"], x["waste"], x["empty"])
            print(stop, (population > 0).sum(), (population == 512).sum(), f"{population.mean():.3f}",
                  *(f"{v[live, cols, t].sum()/population.sum():.5f}" for v in fields))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", type=Path)
    p.add_argument("wiring_csv", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    data = ex.confirm.load(args.panel)
    report(data, ex.census(args.wiring_csv, data), load(args.output, data))
