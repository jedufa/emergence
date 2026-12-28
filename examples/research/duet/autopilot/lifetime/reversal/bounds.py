"""Conservative motor and cue bounds for the original frozen gap screen."""

import argparse
from itertools import product
from collections import Counter
import json

from . import census, native, protocol as q
from .census import FAMILIES, HERE, check, digest, emit, save


def advance(model, box, reading):
    """Integer interval extension of a synchronous, clipped recurrence."""
    result = []
    for sense, links in zip(model.sense, model.links, strict=True):
        endpoints = [sense * x for x in reading]
        lo, hi = min(endpoints), max(endpoints)
        for j, weight in enumerate(links):
            a, b = box[j]
            if weight == 1:
                lo, hi = lo + a, hi + b
            elif weight == -1:
                lo, hi = lo - b, hi - a
        result.append((min(1023, max(-1023, lo)), min(1023, max(-1023, hi))))
    return tuple(result)


def choices(model, box):
    possible = [range(native.sign(lo), native.sign(hi) + 1) for lo, hi in box]
    return {native.winner(model.score(signs)) for signs in product(*possible)}


def at_forks(model, plan):
    box = tuple((h, h) for h in model.initial)
    for i, key in enumerate(plan.cues):
        for x in q.CUES[plan.family][key]:
            box = advance(model, box, (x, x))
        # Deliberately allow ANY integer feedback between the two extremes.
        box = advance(model, box, (q.LOW, q.HIGH))
        if i + 1 in q.GAP_AFTER:
            for _ in range(plan.gaps[q.GAP_AFTER.index(i + 1)]):
                box = advance(model, box, (q.NEUTRAL, q.NEUTRAL))
            yield box
            if i + 1 == q.GAP_AFTER[-1]:
                return


def possible_hits(model, box, cues, desired):
    """Count cue-wise upper bounds, allowing a different sign choice at each cue."""
    count = 0
    for cue, target in zip(cues, desired, strict=True):
        out = box
        for x in cue:
            out = advance(model, out, (x, x))
        count += target in choices(model, out)
    return count


def split(box):
    widths = [b - a for a, b in box]
    j = widths.index(max(widths))
    lo, hi = box[j]
    check(lo < hi, "cannot split singleton")
    middle = (lo + hi) // 2
    for part in ((lo, middle), (middle + 1, hi)):
        yield box[:j] + (part,) + box[j+1:]


def can_score(model, box, cues, target, budget=20000):
    """Exclude only when every covering box provably misses three hits."""
    todo = [box]
    visited = 0
    while todo and visited < budget:
        current = todo.pop()
        visited += 1
        if possible_hits(model, current, cues, target) < 3:
            continue
        if all(lo == hi for lo, hi in current):
            return dict(status="relaxed-witness", visited=visited, point=[a for a, _ in current])
        todo.extend(split(current))
    return dict(status="unknown" if todo else "excluded", visited=visited)


def reduce_model(model):
    """Prove that a scalar determines every winner, or return no certificate."""
    if not model.n or model.sense[0] != 1 or model.links[0] != (-1,):
        return None
    # First try arbitrary independent values of the other rows.
    table = []
    for sign in (-1, 0, 1):
        possible = {native.winner(model.score((sign, *tail)))
                    for tail in product((-1, 0, 1), repeat=model.n - 1)}
        if len(possible) != 1:
            break
        table.append(next(iter(possible)))
    if len(table) == 3:
        return "first-row", table
    # Otherwise test for an invariant one-dimensional subspace.
    # Each row senses s_i*x, subtracts its own old value and has no
    # cross-link. The symmetric clip commutes with s_i in {-1,0,1}.
    if all(row[-1] == -1 and not any(row[:-1]) and h == s * model.initial[0]
           for h, s, row in zip(model.initial, model.sense, model.links, strict=True)):
        table = [native.winner(model.score(tuple(s * sign for s in model.sense))) for sign in (-1, 0, 1)]
        return "signed-copies", table
    return None


def scalar_certificate(model, plan):
    reduced = reduce_model(model)
    if reduced is None:
        return None
    rule, table = reduced
    patterns = Counter()
    for before in range(-1023, 1024):
        pattern = []
        for cue in q.CUES[plan.family]:
            h = before
            for x in cue:
                h = min(1023, max(-1023, x - h))
            pattern.append(table[native.sign(h) + 1])
        patterns["".join(map(str, pattern))] += 1
    maxima = []
    for index in q.GAP_AFTER:
        for branch in q.HISTORIES:
            targets = [plan.target(i, index, branch) for i in range(4)]
            maxima.append(max(sum(int(v) == target for v, target in zip(pattern, targets, strict=True))
                              for pattern in patterns))
    return dict(rule=rule, table=table, patterns=dict(patterns), maxima=maxima,
                excluded=min(maxima) < 3)


def assess(cap, plan):
    model = native.Model(cap)
    if not model.ceiling()["gap_both"]:
        return dict(status="structural")
    certificate = scalar_certificate(model, plan)
    if certificate and certificate["excluded"]:
        return dict(status="scalar", certificate=certificate)
    queries = []
    for index, box in zip(q.GAP_AFTER, at_forks(model, plan), strict=True):
        for branch in q.HISTORIES:
            targets = [plan.target(i, index, branch) for i in range(4)]
            result = can_score(model, box, q.CUES[plan.family], targets)
            queries.append(dict(gap=index, branch=branch, box=box, target=targets, **result))
    excluded = any(qry["status"] == "excluded" for qry in queries)
    return dict(status="cue" if excluded else "unresolved", queries=queries)


def report():
    result = dict(scope="fixed genotype, age snapshot, native base, gain, cue and gap schedule; "
                        "arbitrary feedback 12..84 at every training opportunity", families={})
    for family in FAMILIES:
        rows = census.read(HERE / "data", family)
        profile = dict(assigned=len(rows), tested=0, structural=0, cue=0, scalar=0, unresolved=0, reviewed=[])
        for row in rows:
            if row["capture"] is None:
                continue
            profile["tested"] += 1
            plan = q.schedule(row["seed"], family)
            outcome = assess(row["capture"], plan)
            profile[outcome["status"]] += 1
            if outcome["status"] != "structural":
                profile["reviewed"].append(dict(seed=row["seed"], uid=int(row["capture"]["agent"]), **outcome))
        profile["census_sha256"] = digest(b"".join(map(emit, rows)))
        result["families"][family] = profile
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--record", action="store_true")
    args = cli.parse_args()
    result = report()
    payload = (json.dumps(result, indent=2, sort_keys=True) + "\n").encode()
    path = HERE / "data/bounds.json"
    if args.record:
        save(path, payload)
    else:
        check(path.read_bytes() == payload, "changed bounds")
    for f, r in result["families"].items():
        print(f, {k: v for k, v in r.items() if k != "reviewed"})
        for a in r["reviewed"]:
            print(a["seed"], a["status"], [(b["status"], b["visited"]) for b in a.get("queries", [])])
