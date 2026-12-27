"""Paired percentile bootstrap for one prespecified family of contrasts."""
from collections.abc import Mapping

import numpy as np


def summarize(effects, seed=12345, draws=20000):
    """Supply one difference per origin in the same order for every endpoint.

    Keep extinct starts and exact ties. Resample whole origins with replacement.
    The family bounds use two-sided Bonferroni tails. Positive means the lower
    family bound exceeds zero. Constant samples give point intervals.
    """
    if not isinstance(effects, Mapping) or not effects:
        raise ValueError("expected a nonempty family of contrasts")
    if isinstance(draws, bool) or not isinstance(draws, (int, np.integer)) or draws < 1:
        raise ValueError("draws must be a positive integer")
    columns = [np.asarray(v, dtype=float) for v in effects.values()]
    n, m = columns[0].size, len(columns)
    if not n or any(x.shape != (n,) or not np.isfinite(x).all() for x in columns):
        raise ValueError("expected equally sized, nonempty vectors of finite differences")

    rng = np.random.default_rng(seed)
    means = np.empty((m, draws))
    # Limit index and data buffers to about 2 MiB each (or one origin sample).
    batch = max(1, 262144 // n)
    for start in range(0, draws, batch):
        stop = min(draws, start + batch)
        indices = rng.integers(0, n, size=(stop - start, n))
        for j, x in enumerate(columns):
            means[j, start:stop] = x[indices].mean(axis=1)

    tail = .025 / m
    bounds = np.quantile(means, [.025, .975, tail, 1 - tail], axis=1, overwrite_input=True)
    results = []
    for name, x, limits in zip(effects, columns, bounds.T):
        lo, hi, family_lo, family_hi = map(float, limits)
        wins, losses = int(np.count_nonzero(x > 0)), int(np.count_nonzero(x < 0))
        results.append(dict(name=name, n=n, mean=float(x.mean()), lower95=lo, upper95=hi,
                            lower_family=family_lo, upper_family=family_hi, wins=wins,
                            ties=n - wins - losses, losses=losses, positive=int(family_lo > 0)))
    return results
