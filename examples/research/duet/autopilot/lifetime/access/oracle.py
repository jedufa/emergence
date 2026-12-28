"""Independent enumeration, including masked point attempts and restored cold starts."""

from itertools import chain

from ..reversal import native, protocol as q
from ..reversal.census import check, digest, p

CODES = ("raw", "cue", "feedback", "both", "all")
N = 18


def requests(row, family):
    seed = row["seed"]
    plan = q.schedule(seed, family)
    strands, _, _, _, base, _ = p.decode(row["capture"])
    fields = [seed]
    for strand in strands:
        fields.extend([p.OFFSETS.index(len(strand)), *strand])
    fields.extend([*base, *chain.from_iterable(q.CUES[family]), *plan.cues,
                   *(int(k in plan.gather) for k in range(4)), *plan.changes, *plan.gaps])
    return (" ".join(map(str, fields)) + "\n").encode()


def offered(strands):
    yield -1, -1, 0
    for side, strand in enumerate(strands):
        for site in range(len(strand)):
            for change in (-1, 1):
                yield side, site, change


def modify(strands, side, site, step):
    copy = [s[:] for s in strands]
    if side != -1:
        copy[side][site] = min(3, max(-3, copy[side][site] + step))
    return copy


def expressed(strands, side, site, step):
    if side == -1:
        return False
    changes = modify(strands, side, site, step)
    current = sum(s[site] for s in strands if len(s) > site)
    new = sum(s[site] for s in changes if len(s) > site)
    offset = site - max(k for k in p.OFFSETS if k <= site)
    if 2 <= offset < 9:
        return new != current
    if offset == 0 or (offset >= 9 and offset % 2 == 1):
        return native.sign(new) != native.sign(current)
    return False


def measure(strands, base, plan, code):
    # Derive a zero-state controller without touching the actual historical capture.
    n = p.OFFSETS.index(max(map(len, strands)))
    vec = lambda elements: " ".join(map(str, elements))
    model = native.Model(dict(agent="1", first_strand=vec(strands[0]), second_strand=vec(strands[1]),
                              native_scores=vec(base), factual_hidden=vec([0] * n), prefix="", oldest_first="",
                              gain="96", actual=str(native.winner(base))))
    cues = [tuple(x - (48 if code in ("cue", "both", "all") else 0) for x in pair)
            for pair in q.CUES[plan.family]]

    def choose(state, key):
        for x in cues[key]:
            state = model.step(state, x, False)
        scores = model.score(state)
        return state, scores, native.winner(scores)

    probes, metrics, branches = {}, [], {}
    for branch in q.HISTORIES:
        h = model.initial
        events, probes[branch] = [], []
        for i, key in enumerate(plan.cues):
            h, _, action = choose(h, key)
            feedback = q.earned(action, plan.target(key, i, branch))
            events.append(q.Event(0, model.uid, cues[key], action, feedback))
            h = model.step(h, feedback - (48 if code in ("feedback", "both", "all") else 0), False)
            if i + 1 in q.GAP_AFTER:
                delay = plan.gaps[q.GAP_AFTER.index(i + 1)]
                for _ in range(delay):
                    h = model.step(h, 0 if code == "all" else 48, False)
                for k in range(4):
                    probes[branch].append(choose(h, k))
        b = branches[branch] = q.measure(plan, events, branch)
        metrics.extend((b["hits"], b["misses"], *b["post"], *b["last"]))
    pairs = list(zip(*probes.values(), strict=True))
    for j in range(3):
        metrics.append(sum(a[j] != b[j] for a, b in pairs))
    gaps = []
    for gap, index in enumerate(q.GAP_AFTER):
        good = sum(a[-1] == plan.target(k, index, "informative")
                   and b[-1] == plan.target(k, index, "opposite")
                   for k, (a, b) in enumerate(pairs[4 * gap:4 * gap + 4]))
        gaps.append(dict(both_correct=good))
        metrics.append(good)
    metrics.append(int(q.screen(branches, gaps)))
    return metrics


def audit(values):
    check(len(values) == N, "response width")
    passed = True
    for start in (0, 6):
        hits, misses, a, b, x, y = values[start:start + 6]
        check(0 <= hits <= 64 - misses <= 64 and a + b <= hits, "hits and misses")
        check(0 <= x <= 8 and 0 <= y <= 8 and 0 <= a - x <= 8 and 0 <= b - y <= 8, "window")
        passed &= min(a, b) >= 12 and min(x, y) >= 6
    hidden, scores, switches, u, v, flag = values[12:]
    check(0 <= u <= 4 and 0 <= v <= 4 and u + v <= switches <= scores <= hidden <= 8,
          "gap hierarchy")
    check(flag == int(passed and min(u, v) >= 3), "screen")


def verify_rows(rows, lines, family):
    for row in rows:
        if not row["capture"]:
            yield row, [], 0
            continue
        seed = row["seed"]
        plan = q.schedule(seed, family)
        strands, _, _, _, base, _ = p.decode(row["capture"])
        count = 2 * sum(map(len, strands))
        pick = 1 + int(digest(f"duet-access-v1/{family}/{seed}".encode()), 16) % count if count else 0
        records, checks = [], 0
        for ordinal, proposal in enumerate(offered(strands)):
            line = next(lines, None)
            check(line is not None, "missing proposal")
            parts = list(map(int, line.split()))
            changed = modify(strands, *proposal)
            active = int(expressed(strands, *proposal))
            check(len(parts) == 7 + N * len(CODES) and parts[:7] ==
                  [seed, ordinal, *proposal, int(changed != strands), active], "proposal identity")
            arms = {}
            for j, code in enumerate(CODES):
                v = parts[7 + j * N:7 + (j + 1) * N]
                audit(v)
                if ordinal and not active:
                    check(v == records[0]["arms"][code], "silent site change")
                if ordinal in (0, pick) or v[-1]:
                    check(v == measure(changed, base, plan, code), "independent dense response")
                    checks += 1
                arms[code] = v
            records.append(dict(proposal=list(proposal), changed=int(changed != strands),
                                expressed=active, arms=arms))
        check(len(records) == 1 + count, "coverage")
        yield row, records, checks
    check(next(lines, None) is None, "extra proposal")
