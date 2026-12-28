"""Reconstruct challenge-duration contrasts from audited ERG logical work.

See DURATION_PLAN.md and TRIANGLE.md. The 7,400-origin suffix uses only
quantities identified on both the full and nested 792-origin cohorts.
No per-founder duration, individual lifespan or variance is inferred.
"""
from fractions import Fraction
from itertools import combinations
import json

if __package__:
    from . import verify
else:
    import verify

N, P, H = 8192, verify.PREFIX, verify.CHALLENGE
C, L, W, R, X = "copy", "lag3", "withdraw", "row3", "exchange"
CODES = {C: (1, 0, 0), L: (1, 0, 4), W: (1, 0, 1), R: (1, 0, 2), X: (1, 2, 0)}
DESIGNS = {"copy8192": (C, L, W, R, X), "mark_lag": (W, L),
           "mark_intact": (W, C), "row_lag": (R, L), "switch_lag": (X, L),
           "intact_lag": (C, L), "structure8192": (C, R, X)}

# Keep algebraic keys independent of the two sets of registered filenames.
NAMES = {
    N: {name: name for name in DESIGNS},
    792: {name: "copy792" if name == "copy8192" else name + "792"
          for name in DESIGNS if name not in ("intact_lag", "structure8192")},
}
REGISTERED = {stem: (n, DESIGNS[key]) for n, names in NAMES.items() for key, stem in names.items()}


def identify(work):
    """Solve exact linear queries from complete sums, leaving free terms unknown.

    For the triangle this is 2W = (W+C) + (W+L) - (C+L). The same
    elimination recovers C-L from only two sums and checks extra equations.
    Every output is integer-valued, including differences and implicit sums.
    """
    basis = {}

    def reduce_row(plus, minus=(), rhs=0):
        row = [Fraction((a in plus) - (a in minus)) for a in CODES] + [Fraction(rhs)]
        for col, pivot in sorted(basis.items()):
            row = [v - row[col] * w for v, w in zip(row, pivot)]
        return row

    for name, ticks in work.items():
        row = reduce_row(DESIGNS[name], rhs=ticks)
        col = next((i for i, v in enumerate(row[:-1]) if v), None)
        if col is None:
            verify.require(not row[-1], "inconsistent logical sums")
        else:
            basis[col] = [v / row[col] for v in row]

    def value(plus, minus=()):
        row = reduce_row(plus, minus)
        if any(row[:-1]):
            return None
        verify.require(row[-1].denominator == 1, "nonintegral tick count")
        return -int(row[-1])

    totals = {a: t for a in CODES if (t := value((a,))) is not None}
    verify.require(all(t >= 0 for t in totals.values()), "negative logical ticks")
    sums = {k: t for k, arms in DESIGNS.items() if (t := value(arms)) is not None}
    differences = {(a, b): t for a, b in combinations((C, W, R, X, L), 2)
                   if (t := value((a,), (b,))) is not None}
    return totals, sums, differences


def solve(work):
    """Return all uniquely identified logical arm totals, each including D."""
    return identify(work)[0]


def contrast(delta, entrants, left, right, flips, founders=N):
    """Bound the signed tick contribution from entrants dying in both arms.

    Each one-arm survivor contributes between 0 and H-1 ticks in its winning
    direction. A failure can die on the last tick. Common survivors contribute
    zero. Without paired flips, use conservative limits from the two margins.
    """
    cap = H - 1
    verify.require(0 <= left <= entrants <= founders and 0 <= right <= entrants,
                   "inconsistent survival counts")
    # Even absent a pair table, only failures in the shorter-lived arm
    # can contribute to the corresponding absolute advantage.
    verify.require(-cap * (entrants - left) <= delta <= cap * (entrants - right),
                   "impossible joint-failure contribution")
    if flips is None:
        positive, negative = min(left, entrants - right), min(right, entrants - left)
        joint_max = entrants - max(left, right)
    else:
        positive, negative = flips
        joint_max = entrants - left - negative
        verify.require(min(positive, negative, joint_max) >= 0 and
                       left - positive == right - negative >= 0,
                       "discordant pair counts")
    low = max(delta - cap * positive, -cap * joint_max)
    high = min(delta + cap * negative, cap * joint_max)
    verify.require(low <= high, "impossible joint-failure contribution")
    return {
        "ticks": delta, "per_assigned": delta / founders,
        "per_entrant": delta / entrants if entrants else None,
        "left_only_survivors": positive if flips is not None else None,
        "right_only_survivors": negative if flips is not None else None,
        "joint_failure_ticks_bounds": [low, high],
        "minimum_joint_failures_favoring_left": (max(0, low) + cap - 1) // cap,
        "minimum_joint_failures_favoring_right": (max(0, -high) + cap - 1) // cap,
    }


def development_bounds(entrants, survivors, work, physical, totals, founders=N):
    """Intersect necessary integer limits on the common development sum.

    Each child invocation reuses at most k-1 copies of each development
    history. A batch or allocation split can force a repeated prefix. Physical
    savings give only a lower bound, even when nominal batch sizes are even.
    """
    low, high = entrants * P + founders - entrants, founders * P
    for name, logical in work.items():
        arms = DESIGNS[name]
        k = len(arms)
        if name in physical:
            low = max(low, (logical - physical[name] + k - 2) // (k - 1))
        minimum = sum(entrants + survivors[a] * (H - 1) for a in arms)
        low = max(low, (logical - k * entrants * H + k - 1) // k)
        high = min(high, (logical - minimum) // k)
    for arm, value in totals.items():
        verify.require(0 <= value <= founders * (P + H), "arm logical ticks")
        low = max(low, value - entrants * H)
        high = min(high, value - entrants - survivors[arm] * (H - 1))
    verify.require(low <= high, "no feasible common development sum")
    return [low, high]


def collect(panels, founders):
    """Check all direct observations of the requested cohort, excluding holds."""
    verify.require(founders in NAMES, "unregistered duration cohort")
    names = NAMES[founders]
    work, physical, survivors, flips, held = {}, {}, {}, {}, []
    engines, entries, sources = set(), set(), set()
    for stem, (plan, record) in panels.items():
        arms = tuple(a["arm_id"] for a in plan["arms"])
        if stem in REGISTERED:
            verify.require(REGISTERED[stem] == (plan["founders"], arms), "unexpected duration design")
        if plan["founders"] != founders:
            continue
        name = next((k for k, v in DESIGNS.items() if v == arms), None)
        if name not in names:
            continue
        verify.require(plan["control_arm"] == arms[0] and
                       verify.check_plan(plan) == {a: CODES[a] for a in arms}, "wrong arm codes")
        verify.check(plan, record)
        if record["state"] == "held":
            held.append(stem)
            continue
        engines.add(record["engine_sha256"])
        sources.add(record["source_revision"])
        perf = record["performance"]
        ticks = perf["logical_world_ticks"]
        verify.require(work.setdefault(name, ticks) == ticks, "logical replay drift")
        physical[name] = min(physical.get(name, ticks), perf["physical_world_ticks"])
        for arm in record["summary"]["arms"]:
            entries.add(arm["challenge_entrants"])
            count = arm["survived_challenge"]
            verify.require(survivors.setdefault(arm["arm_id"], count) == count, "survival drift")
        for pair in record["summary"]["contrasts"]:
            a, b = pair["control_arm"], pair["treatment_arm"]
            counts = pair["negative_pairs"], pair["positive_pairs"]
            verify.require(flips.setdefault((a, b), counts) == counts, "paired replay drift")
            flips[b, a] = counts[::-1]
    verify.require(len(engines) <= 1 and len(entries) <= 1, "engine or challenge entry drift")
    return dict(founders=founders, engine=next(iter(engines), None), sources=sources,
                entrants=next(iter(entries), None), held=held, survivors=survivors,
                flips=flips, work=work, physical=physical)


def check_pairs(entrants, survivors, flips):
    """Require nonnegative cells and feasible intersections of paired triples."""
    joint = {}
    for (a, b), (loss, gain) in flips.items():
        both = survivors[a] - loss
        verify.require(both == survivors[b] - gain and
                       min(gain, loss, both, entrants - loss - gain - both) >= 0,
                       "non-nested paired cells")
        joint[a, b] = both
    for a, b, c in combinations(survivors, 3):
        if all(pair in joint for pair in ((a, b), (a, c), (b, c))):
            ab, ac, bc = joint[a, b], joint[a, c], joint[b, c]
            x, y, z = survivors[a], survivors[b], survivors[c]
            low = max(0, ab + ac - x, ab + bc - y, ac + bc - z)
            high = min(ab, ac, bc, entrants - x - y - z + ab + ac + bc)
            verify.require(low <= high, "inconsistent three-arm survival table")


def structural_bounds(five_sum, totals, entrants, survivors, development_low):
    """Bound R-L and X-L using complete panels only, even without their pairs.

    Every entrant executes at least one challenge tick. Each survivor
    contributes another H-1. The minimum common development work bounds
    the maximum possible challenge work in L. The five-arm equation then
    bounds the opposite arm. Endpoints are outer bounds, not observations.
    """
    combined = five_sum - totals[C] - totals[W] - 3 * totals[L]
    lower = {a: development_low + entrants + (H-1)*survivors[a] - totals[L]
             for a in (R, X)}
    result = {"combined_extra_ticks": combined}
    for arm, other in ((R, X), (X, R)):
        upper = min(combined - lower[other], (H-1)*(entrants-survivors[L]))
        lo = max(lower[arm], combined - (H-1)*(entrants-survivors[L]))
        verify.require(lo <= upper, "impossible structural duration bounds")
        if arm in totals:
            verify.require(lo <= totals[arm] - totals[L] <= upper, "structural difference")
        result[arm + "_minus_lag3"] = [lo, upper]
    return result


def summary(sample):
    n, work, entrants = sample["founders"], sample["work"], sample["entrants"]
    survivors, flips = sample["survivors"], sample["flips"]
    names = NAMES.get(n, NAMES[N])
    result = {"held": sorted(sample["held"]), "missing": sorted(names[k] for k in names if k not in work),
              "logical_work": {names[k]: v for k, v in work.items()},
              "source_revisions": sorted(sample["sources"]), "differences": {}}
    if entrants is None:
        return result
    verify.require(0 <= entrants <= n and all(0 <= s <= entrants for s in survivors.values()),
                   "non-nested entrants or survivors")
    check_pairs(entrants, survivors, flips)
    totals, sums, differences = identify(work)
    if n == 7400:
        # Some contrasts are known by two different complete sets of equations.
        # Keep a result only when identifiable separately in each cohort.
        for target, key in ((totals, "totals"), (differences, "differences")):
            for k, v in sample[key].items():
                verify.require(target.setdefault(k, v) == v, "inconsistent suffix difference")
        # Do not present an implied sum as a direct paired measurement.
        result["derived_sums"] = {k: result["logical_work"].pop(k) for k in sample["derived_sums"]}
    bounds = development_bounds(entrants, survivors, sums, sample["physical"], totals, n)
    if n == 7400:
        low, high = sample["bounds"]
        bounds = [max(low, bounds[0]), min(high, bounds[1])]
        verify.require(bounds[0] <= bounds[1], "infeasible suffix development")
    result.update(founders=n, entrants=entrants, arm_logical_ticks=totals, development_bounds=bounds)
    if "copy8192" in sums and {C, W, L} <= totals.keys() and {R, X} <= survivors.keys():
        result["structural_bounds"] = structural_bounds(
            sums["copy8192"], totals, entrants, survivors, bounds[0])
    for (a, b), delta in differences.items():
        result["differences"][a + "_minus_" + b] = contrast(
            delta, entrants, survivors[a], survivors[b], flips.get((a, b)), n)
    result["lag_survival"] = {
        a: {"losses_on_substitution": flips[a, L][0], "gains_on_substitution": flips[a, L][1]}
        for a in (C, W, R, X) if (a, L) in flips}
    return result


def subtract(full, prefix):
    """Subtract exactly matched observations. Never subtract hardware work."""
    def delta(a, b):
        return {k: a[k] - b[k] for k in a.keys() & b.keys()}

    result = dict(founders=7400, work={}, entrants=None, physical={}, survivors={}, flips={},
                  sources=full["sources"] | prefix["sources"], held=full["held"] + prefix["held"])
    large, small = summary(full), summary(prefix)
    if not full["work"] or not prefix["work"]:
        return result
    verify.require(full["engine"] == prefix["engine"], "incompatible cohort engines")
    large_t, large_s, large_d = identify(full["work"])
    small_t, small_s, small_d = identify(prefix["work"])
    sums = delta(large_s, small_s)
    # Paired survival can still be matched when duration was not identified.
    lo, hi = large["development_bounds"]
    p_lo, p_hi = small["development_bounds"]
    common = full["flips"].keys() & prefix["flips"].keys()
    result.update(work=sums, entrants=full["entrants"] - prefix["entrants"],
                  survivors=delta(full["survivors"], prefix["survivors"]),
                  flips={k: tuple(x - y for x, y in zip(full["flips"][k], prefix["flips"][k]))
                         for k in common},
                  totals=delta(large_t, small_t), differences=delta(large_d, small_d),
                  bounds=(lo - p_hi, hi - p_lo),
                  derived_sums=sorted(sums.keys() - (full["work"].keys() & prefix["work"].keys())))
    return result


def analyze(panels, founders=N):
    """Analyze the 8,192 cohort, its 792 prefix, or their matched 7,400 suffix."""
    if founders == 7400:
        return summary(subtract(collect(panels, N), collect(panels, 792)))
    return summary(collect(panels, founders))


if __name__ == "__main__":
    panels = verify.verify()
    print(json.dumps({str(n): analyze(panels, n) for n in (N, 792, 7400)}, sort_keys=True, indent=2))
