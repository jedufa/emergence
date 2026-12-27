"""Audit the two retention panels and evaluate a cross-panel diagnostic.

Input is the directory containing absence.csv and spacing.csv. Read only.
The replication unit is one paired origin in every calculation.
"""
import argparse
from pathlib import Path

import numpy as np
if __package__:
    from . import absence, spacing
else:
    import absence
    import spacing

DEN = 256 * 16 * 7
# Protocol order, independent of the two studies' contrast implementations.
WITHDRAWAL = ("both only_b", "both only_a", "both neither", "both only_b a2",
              "both only_a b1", "no_mutation only_b", "uniform only_b",
              "pulses only_b", "pulses front", "pulses uniform",
              "pulses only_b joint", "pulses only_b return")
SPACING = tuple("pulses " + k for k in "only_b front recent ends middle last uniform".split()) + (
    "recent front", "no_mutation only_b", "no_network only_b", "no_native only_b",
    "no_network no_native", "no_network no_native a2")


def audit(data, study, comparisons, seed):
    def value(arm, metric="transfer"):
        if metric in ("transfer", "return"):
            return (data[arm, metric]["alive"] > 0).astype(float)
        return data[arm, "probe"][metric] / DEN

    def delta(a, b, *metric):
        return value(a, *metric) - value(b, *metric)

    x = np.column_stack([delta(*spec.split()) for spec in comparisons])
    np.testing.assert_array_equal(x, np.column_stack(list(study.effects(data).values())))
    n, m = x.shape
    samples = np.random.default_rng(seed).integers(0, n, (20000, n))
    means = np.vstack([x[batch].mean(axis=1) for batch in np.array_split(samples, 100)])
    tail = .025 / m
    limits = np.quantile(means, [tail, 1-tail], axis=0)
    for spec, d, (low, high) in zip(comparisons, x.T, limits.T):
        print(spec, f"{100*d.mean():+.2f} [{100*low:+.2f}, {100*high:+.2f}]",
              sum(d > 0), sum(d == 0), sum(d < 0))
    print("path, donor, transfer, returning source, transfer only, source only, A2, B1, joint")
    for mode in study.MODES:
        donor = data[mode, "t6144"]["alive"] > 0
        transfer, source = value(mode) > 0, value(mode, "return") > 0
        print(mode, sum(donor), sum(transfer), sum(source), sum(transfer & ~source),
              sum(source & ~transfer), *(round(100*value(mode, k).mean(), 3)
                                         for k in ("a2", "b1", "joint")))


def auc(score, outcome):
    """Probability a successful origin outranks a failure, splitting ties."""
    gap = score[outcome, None] - score[~outcome]
    return np.mean(gap > 0) + .5 * np.mean(gap == 0)


def diagnose(data, threshold=None):
    """Restrict only this diagnostic to living B-only donors."""
    arm = "only_b"
    keep = data[arm, "t6144"]["alive"] > 0
    before, after = data["shared", "probe"], data[arm, "probe"]
    fresh = data[arm, "transfer"]["alive"][keep] > 0
    source = data[arm, "return"]["alive"][keep] > 0
    initial = data["shared", "transfer"]["alive"][keep] > 0
    print("living donors, initial transfers, initial losses, initial gains", sum(keep),
          sum(initial), sum(initial & ~fresh), sum(~initial & fresh))
    print("B-only donor sizes", np.unique(data[arm, "t6144"]["alive"][keep]))
    for path in ("only_b", "no_mutation"):
        probed = data[path, "probe"]
        print(path, "A2 down, B1 up, joint down",
              sum(probed["a2"][keep] < before["a2"][keep]),
              sum(probed["b1"][keep] > before["b1"][keep]),
              sum(probed["joint"][keep] < before["joint"][keep]))
    print("probe means among living donors, A2, B1, joint, majority share (%)")
    for mode in ("shared", "only_b", "no_mutation"):
        p = data[mode, "probe"]
        print(mode, *(round(100*p[key][keep].mean()/DEN, 3) for key in ("a2", "b1", "joint")),
              round(100*p["majority"][keep].mean()/256, 3))
    if ("no_network", "transfer") in data:
        print("discordant survival with both mutation sources off vs circuit mutation off",
              sum((data["no_network", "transfer"]["alive"] > 0) !=
                  (data["no_mutation", "transfer"]["alive"] > 0)))
    a = after["a2"][keep]
    if threshold is None:
        # Maximize sensitivity + specificity using the first panel only.
        # The smallest observed tied threshold wins.
        def objective(c):
            return sum(a[fresh] >= c) * sum(~fresh) + sum(a[~fresh] < c) * sum(fresh)
        threshold = max(np.unique(a), key=objective)
    print("A2 threshold", threshold, threshold / DEN)
    for name, response in (("transfer", fresh), ("return", source)):
        print(name, "AUC, mean for successful and failed origins")
        for label, scores in (("prior_A2", before["a2"]), ("A2", after["a2"]),
                              ("change_A2", after["a2"] - before["a2"]),
                              ("B1", after["b1"]), ("joint", after["joint"]),
                              ("majority_count", after["majority"])):
            score = scores[keep]
            scale = 256 if label == "majority_count" else DEN
            print(label, f"{auc(score, response):.3f}",
                  *(round(100*score[mask].mean()/scale, 3) for mask in (response, ~response)))
        for rule, high in (("A2 threshold", a >= threshold),
                           ("any majority", after["majority"][keep] > 0)):
            print(rule, "TP FP FN TN", sum(high & response), sum(high & ~response),
                  sum(~high & response), sum(~high & ~response))
    return threshold


def main(root):
    threshold = None
    for study, name, comparisons, seed in ((absence, "absence", WITHDRAWAL, 86837),
                                            (spacing, "spacing", SPACING, 91477)):
        data = study.load(root / (name + ".csv"))
        print(name, "paired contrasts in percentage points")
        audit(data, study, comparisons, seed)
        threshold = diagnose(data, threshold)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    main(p.parse_args().root)
