"""Policies see original survey rows, field identifiers and one purchased pair per yield."""
from fractions import Fraction
from prospect import policy as v1

NAMES = ("fixed_two", "v1", "v2")
PAIR_LIMIT = 32
WORST = 2 * 14_400


def allowance(cohort):
    """Two original challenge rounds plus one dispatch reserve. No alternate costs."""
    return 2 * sum(x["challenge_ticks"] for x in cohort.values()) + WORST


def uncertain(row, history):
    flags = v1.find(row, history)
    return (v1.error(row) and not flags["replicated_error"]) or flags["losses"] == 1


def third(row, history):
    """Rank the single optional extra probe. Lower ranks go first."""
    flags = v1.find(row, history)
    if uncertain(row, history):
        return 0, v1.boundary(row), row["seed"]
    if flags["field_sensitive"] or not row["end"]:
        return None
    # Mean active agent decisions per world tick in both arms together.
    # This is an observable stress proxy, not a population census.
    density = Fraction(sum(p["decisions"] for p in history), sum(p["ticks"] for p in history))
    if density < 3 * 512 // 4:
        return 1, density, row["seed"]
    return None


def schedule(name, cohort, fields):
    """Yield (seed, field, reason). Receive a single measured pair by send()."""
    if name not in NAMES:
        raise ValueError(f"Unknown policy {name}")
    history = {s: [] for s in cohort}
    if name == "v1":
        for wave in range(3):
            # Freeze a wave before seeing any of its answers.
            for s, f in v1.choose(cohort, fields, history, wave):
                history[s].append((yield s, f, f"wave {wave + 1}"))
        return
    for s in cohort:
        history[s].append((yield s, fields[0], "screen"))
    if name == "fixed_two":
        for s in cohort:
            yield s, fields[1], "uniform second visit"
        return
    # Allocate the second visit first to unresolved cases and original survivors.
    # If capacity permits, exchange at most one remaining second for a third.
    priority = sorted(cohort, key=lambda s: (
        not uncertain(cohort[s], history[s]), not bool(cohort[s]["end"]),
        v1.boundary(cohort[s]), s))
    cover = []
    for s in priority:
        if uncertain(cohort[s], history[s]) or cohort[s]["end"]:
            history[s].append((yield s, fields[1], "confirm or retest survivor"))
        else:
            cover.append(s)
    if not cover:
        return
    candidates = [third(cohort[s], seen) for s, seen in history.items() if len(seen) == 2]
    selected = min((x for x in candidates if x is not None), default=None)
    if selected:
        tier, _, s = selected
        yield s, fields[2], "unresolved third visit" if tier == 0 else "low-density third visit"
    # Preserve the survey's blind audit draws first, then unconfirmed field flips,
    # then threshold-adjacent cases. A skipped second is not a negative result.
    cover.sort(key=lambda s: (cohort[s]["selection"] != "audit",
                              not v1.find(cohort[s], history[s])["field_sensitive"],
                              v1.boundary(cohort[s]), s))
    for s in (cover[:-1] if selected else cover):
        yield s, fields[1], "coverage"
