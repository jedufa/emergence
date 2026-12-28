"""Streaming paired analysis of verified vector4 chunks, with one vote per origin."""

from collections import Counter
import csv
from hashlib import sha256
from itertools import islice
import json
from math import erfc, sqrt

import numpy as np

from five_hour_plan import INTERVENTIONS

ARMS = [(mode, op) for mode, actions in enumerate(INTERVENTIONS) for op in actions]
TITLES = ["Intact copy minus fresh signs", "Extra reliance on older energy in copy"]


def result_rows(root):
    for folder in sorted((root / "durable/vector4/run/chunks").glob("[0-9]*")):
        receipt = json.loads((folder / "receipt.json").read_bytes())
        path = folder / "results.csv"
        if sha256(path.read_bytes()).hexdigest() != receipt["sha256"]:
            raise ValueError(f"changed result chunk {folder.name}")
        with path.open(newline="") as stream:
            yield from csv.DictReader(stream)


def reduce_panel(root, founders, *, calibration=False):
    """The controller has already matched every ordered input and physical count."""
    rows = result_rows(root)
    scores = np.zeros((founders, len(ARMS)), dtype=np.int8)
    entrants = Counter()
    seen = set()
    entry_hashes = sha256()
    extinction = Counter()
    for i in range(founders):
        group = list(islice(rows, 28))
        if len(group) != 28:
            raise ValueError("partial founder")
        seed = group[0]["seed"]
        fields = [r["field"] for r in group if (r["mode"], r["intervention"]) == ("0", "0")]
        if len(fields) != 4 or len({seed, *fields}) != 5 or seen.intersection([seed, *fields]):
            raise ValueError("founder or food key collision")
        seen.update([seed, *fields])
        prefixes = {}
        outcomes = {}
        for r in group:
            mode = int(r["mode"])
            key = (mode, int(r["intervention"]), r["field"])
            if key in outcomes or r["seed"] != seed or r["law"] != "0":
                raise ValueError("mispaired result")
            fingerprint = (
                r["entry_hash"],
                r["dev_ticks"],
                r["entry_active"],
                r["dev_decisions"],
                r["dev_births"],
            )
            if prefixes.setdefault(mode, fingerprint) != fingerprint:
                raise ValueError(f"fork drift in founder {seed} and mode {mode}")
            alive = int(r["active"]) > 0
            outcomes[key] = int(alive)
            if not alive:
                extinction[(mode, key[1])] += int(r["dev_ticks"]) + int(r["live_ticks"])
        for mode, prefix in sorted(prefixes.items()):
            entrants[mode] += int(prefix[2]) > 0
            entry_hashes.update(f"{seed} {mode} {prefix[0]}\n".encode())
        for j, (mode, op) in enumerate(ARMS):
            scores[i, j] = sum(outcomes[mode, op, field] for field in fields)
    if calibration:
        import mission

        archived = [" ".join(r.values()) for r in rows]
        if archived != mission.historical():
            raise ValueError("calibration tail differs from historical controls")
    elif next(rows, None) is not None:
        raise ValueError("extra founder results")
    counts = {arm: scores[:, i].astype(float) / 4 for i, arm in enumerate(ARMS)}
    benefit = counts[1, 0] - counts[2, 0]
    reliance = benefit - (counts[1, 4] - counts[2, 4])
    contrasts = np.column_stack((benefit, reliance)) * 100
    return {
        "founders": founders,
        "entry_hashes_sha256": entry_hashes.hexdigest(),
        "entry_counts_by_mode": dict(entrants),
        "arms": {
            f"mode {mode} intervention {op}": {
                "fraction_surviving": float(counts[mode, op].mean()),
                "founders_surviving_0_to_4_fields": np.bincount(scores[:, j], minlength=5).tolist(),
                "mean_absolute_extinction_tick_among_losses": (
                    extinction[mode, op] / int(4 * founders - scores[:, j].sum())
                    if scores[:, j].sum() < 4 * founders
                    else None
                ),
            }
            for j, (mode, op) in enumerate(ARMS)
        },
        "sd_pp": contrasts.std(axis=0, ddof=1).tolist(),
        "contrasts": paired_tests(contrasts) if not calibration else [],
    }


def paired_tests(values):
    # Resampling the joint empirical counts is exactly a paired founder bootstrap.
    support, counts = np.unique(values, axis=0, return_counts=True)
    n = len(values)
    rng = np.random.default_rng(20261228)
    samples = rng.multinomial(n, counts / n, size=20000) @ support / n
    lower, upper = np.quantile(samples, (0.025, 0.975), axis=0)
    means = values.mean(axis=0)
    errors = values.std(axis=0, ddof=1) / sqrt(n)
    p = [erfc(abs(m) / (sqrt(2) * s)) if s else 1.0 for m, s in zip(means, errors)]
    first, second = sorted(range(2), key=p.__getitem__)
    adjusted = [1.0, 1.0]
    adjusted[first] = min(1.0, 2 * p[first])
    adjusted[second] = max(adjusted[first], p[second])
    return [
        {
            "contrast": title,
            "estimate_pp": float(means[i]),
            "bootstrap_95_pp": [float(lower[i]), float(upper[i])],
            "standard_error_pp": float(errors[i]),
            "two_sided_p": p[i],
            "holm_p": adjusted[i],
            "positive": int((values[:, i] > 0).sum()),
            "negative": int((values[:, i] < 0).sum()),
            "ties": int((values[:, i] == 0).sum()),
        }
        for i, title in enumerate(TITLES)
    ]
