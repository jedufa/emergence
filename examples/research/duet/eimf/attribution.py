"""What makes the first common decision change after informative feedback?"""
from collections import Counter
from dataclasses import replace

from . import lab
from .protocol import MODES, STOCKS, TASKS, schedule
from .records import digest, integer, require


COMPARISONS = ("unrelated", "omit_second", "reset", "reset_second")
KEYS = ("assigned both_live only_informative only_control neither_live "
        "scheduled_gain shared_gain availability_gain same_bin same_energy "
        "different_state different_private_score different_action middle_exchange "
        "matched_action_split private_exchange bin_exchange conditional "
        "private_gain bin_gain conditional_gain").split()


def _cross(actor, target, a, b):
    """Keep probes at the same tick and scent. Exchange only one channel."""
    both = a.energy > 0 and b.energy > 0
    x = lab.native.winner(actor.scores(a, 0)) if a.energy > 0 else None
    y = lab.native.winner(actor.scores(b, 0)) if b.energy > 0 else None
    delta = (x == target) - (y == target)
    counts = Counter(assigned=1, scheduled_gain=delta)
    if not both:
        counts["availability_gain"] = delta
        counts["only_informative" if x is not None else
               "only_control" if y is not None else "neither_live"] += 1
        return counts, None

    score_a, score_b = actor.model.score(a.private), actor.model.score(b.private)
    bins = tuple(lab.needs.e.clip(s.energy//8-16) for s in (a, b))
    same = bins[0] == bins[1]
    counts.update(both_live=1, shared_gain=delta, same_energy=a.energy == b.energy,
                  same_bin=same, different_state=a.private != b.private,
                  different_private_score=score_a != score_b)
    if x == y:
        return counts, None
    u = lab.native.winner(actor.scores(replace(a, private=b.private), 0))
    v = lab.native.winner(actor.scores(replace(b, private=a.private), 0))
    kind = "private" if (u, v) == (y, x) else "bin" if (u, v) == (x, y) else "conditional"
    require(not same or kind == "private", "matched present drift")
    require(score_a != score_b or kind == "bin", "unaccounted action difference")
    counts.update(different_action=1, middle_exchange={x, y} == {0, 5}, matched_action_split=same)
    counts[kind if kind == "conditional" else kind+"_exchange"] += 1
    counts[kind+"_gain"] += delta
    return counts, dict(kind=kind, target=target, bins=bins, energy=(a.energy, b.energy),
                        states=(a.private, b.private), factual=(x, y), private_exchanged=(u, v),
                        same_observed_inputs=same)


def _values(row):
    require(row["assigned"] == sum(row[k] for k in (
        "both_live", "only_informative", "only_control", "neither_live")), "incomplete probe ledger")
    require(row["scheduled_gain"] == row["availability_gain"] + row["shared_gain"]
            and row["shared_gain"] == row["private_gain"] + row["bin_gain"] + row["conditional_gain"],
            "unaccounted accuracy difference")
    require(row["different_action"] == row["private_exchange"] + row["bin_exchange"] + row["conditional"],
            "unaccounted winner exchange")
    return {k: row[k] for k in KEYS}


def _individual(actor, task, mode, repeats):
    summary = {k: [Counter(), Counter()] for k in COMPARISONS}
    examples = {}
    for rep in range(repeats):
        plan = schedule(task, actor.origin, rep)
        for positive in (True, False):
            a = lab._trace(actor, plan, positive, mode, "archived", "informative")
            for arm in COMPARISONS:
                b = lab._trace(actor, plan, positive, mode, "archived", arm)
                for i, tick in enumerate(plan.changes):
                    probe = next(plan.probes(i, positive))
                    offset = probe.tick - plan.entry - 1
                    require(a[offset][0].tick == b[offset][0].tick == tick+15 and probe.cue == 0,
                            "probe timing mismatch")
                    counts, split = _cross(actor, probe.target, a[offset][2], b[offset][2])
                    summary[arm][i].update(counts)
                    if split:
                        if arm in ("omit_second", "reset_second"):
                            require(i == 1, "premature second intervention effect")
                        key = (arm, i, split["kind"])
                        examples.setdefault(key, dict(arm=arm, window=i+1, tick=probe.tick,
                                                       positive=positive, repeat=rep, **split))
    return dict(origin=actor.origin, uid=actor.uid, examples=list(examples.values()),
                contrasts={k: list(map(_values, pair)) for k, pair in summary.items()})


def build(*, task="T2", stock="32", mode="autonomous", repeats=8, origin=None):
    require(task in TASKS and stock in STOCKS and mode in MODES, "unsupported task context")
    integer(repeats, 1, 8)
    if origin is not None:
        integer(origin, 0, 2**32-1)
    rows = [_individual(a, task, mode, repeats) for a in lab.subjects(stock)
            if origin is None or a.origin == origin]
    require(len(rows) == (126 if origin is None else 1), "unknown or incomplete entrant panel")
    totals = {}
    for arm in COMPARISONS:
        totals[arm] = []
        for i in range(2):
            bucket = Counter()
            for row in rows:
                bucket.update(row["contrasts"][arm][i])
            require(bucket["assigned"] == len(rows)*repeats*2, "wrong assignment count")
            totals[arm].append(_values(bucket))
    return dict(schema="eimf.probe-attribution.v1", assessed=len(rows), repeats=repeats,
                task=task, stock=stock, mode=mode, totals=totals, cases=rows, cases_sha256=digest(rows),
                entry_sha256=lab.ENTRY_SHA, execution_authority=False,
                scope="Detached paired histories at a single frozen middle probe. Other visible inputs "
                      "are fixed. Exchanges describe the immediate readout. They do not identify how "
                      "the earlier states arose or establish learning.")


def markdown(r):
    lines = [f"## First-probe attribution for {r['task']}, stock {r['stock']}, {r['mode']}", "",
             r["scope"], "", f"{r['assessed']} entrants with {r['repeats']} schedule pairs apiece.",
             "Gains count additional correct informative choices. Availability counts the contribution "
             "from pairs where only one copy can answer. For two live copies with different winners, "
             "the private or bin column requires that swapping that channel exchanges both actions. "
             "The remainder depend on the combination.", "",
             "| Control | Change | Both live | Same bin | Winner splits | Matched splits | "
             "Private | Bin | Other |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    gains = ["", "| Control | Change | Total gain | Availability | Private | Bin | Other |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for k in COMPARISONS:
        for i, t in enumerate(r["totals"][k], 1):
            lines.append(f"| {k} | {i} | {t['both_live']}/{t['assigned']} | {t['same_bin']} | "
                         f"{t['different_action']} | {t['matched_action_split']} | "
                         f"{t['private_exchange']} | {t['bin_exchange']} | {t['conditional']} |")
            gains.append(f"| {k} | {i} | {t['scheduled_gain']:+} | {t['availability_gain']:+} | "
                         f"{t['private_gain']:+} | {t['bin_gain']:+} | {t['conditional_gain']:+} |")
    return "\n".join(lines + gains)
