"""Reconstruct challenge-duration contrasts from audited ERG logical work.

See DURATION_PLAN.md. Analyze the 8,192 copy histories and their nested 792
prefix separately. Each includes the pilot. No per-founder duration,
individual lifespan or variance is inferred.
"""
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
           "mark_intact": (W, C), "row_lag": (R, L), "switch_lag": (X, L)}

# Keep algebraic keys independent of the two sets of registered filenames.
NAMES = {
    N: {name: name for name in DESIGNS},
    792: {name: "copy792" if name == "copy8192" else name + "792" for name in DESIGNS},
}
REGISTERED = {stem: (n, DESIGNS[key]) for n, names in NAMES.items() for key, stem in names.items()}


def solve(work):
    """Solve for logical arm totals, each including the same development D."""
    lag = work["mark_intact"] + work["row_lag"] + work["switch_lag"] - work["copy8192"]
    withdraw = work["mark_lag"] - lag
    totals = {C: work["mark_intact"] - withdraw, L: lag, W: withdraw,
              R: work["row_lag"] - lag, X: work["switch_lag"] - lag}
    for name, arms in DESIGNS.items():
        verify.require(sum(totals[a] for a in arms) == work[name], "logical sum")
    return totals


def contrast(delta, entrants, left, right, flips, founders=N):
    """Bound the signed tick contribution from entrants dying in both arms.

    Each one-arm survivor contributes between 0 and H-1 ticks in its winning
    direction. A failure can die on the last tick. Common survivors contribute
    zero. Without paired flips, use conservative limits from the two margins.
    """
    cap = H - 1
    if flips is None:
        positive, negative = min(left, entrants - right), min(right, entrants - left)
        joint_max = entrants - max(left, right)
    else:
        positive, negative = flips
        joint_max = entrants - left - negative
        verify.require(left - positive == right - negative >= 0 and joint_max >= 0,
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


def analyze(panels, founders=N):
    """Summarize one registered cohort. Missing and held work cannot vote."""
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
        if not name:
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
    result = {"held": sorted(held), "missing": sorted(names[k] for k in DESIGNS if k not in work),
              "logical_work": {names[k]: v for k, v in work.items()},
              "source_revisions": sorted(sources), "differences": {}}
    if not work:
        return result
    verify.require(len(engines) == len(entries) == 1, "engine or challenge entry drift")
    entrants = entries.pop()
    totals = solve(work) if not result["missing"] else {}
    result.update(founders=founders, entrants=entrants, arm_logical_ticks=totals,
                  development_bounds=development_bounds(entrants, survivors, work, physical, totals, founders))
    differences = {}
    if "mark_intact" in work and "mark_lag" in work:
        differences[C, L] = work["mark_intact"] - work["mark_lag"]
    if totals:
        for a, b in combinations((C, W, R, X, L), 2):
            differences[a, b] = totals[a] - totals[b]
    for (a, b), delta in differences.items():
        result["differences"][a + "_minus_" + b] = contrast(
            delta, entrants, survivors[a], survivors[b], flips.get((a, b)), founders)
    result["lag_survival"] = {
        a: {"losses_on_substitution": flips[a, L][0], "gains_on_substitution": flips[a, L][1]}
        for a in (C, W, R, X) if (a, L) in flips}
    return result


if __name__ == "__main__":
    panels = verify.verify()
    print(json.dumps({str(n): analyze(panels, n) for n in NAMES}, sort_keys=True, indent=2))
