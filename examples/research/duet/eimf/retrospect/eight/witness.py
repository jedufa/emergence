"""Shortest opportunity under the signed food and gap rules of an isolated entrant."""
from collections import deque


def _offers(phase, noisy):
    # Signed offer after a break. Either new sign is possible after the
    # probabilistic rule flip. A shock changes only this first paid sign.
    if phase == "after":
        for sign in (-1, 1):
            for paid in (sign, -sign) if noisy else (sign,):
                for cue in (-1, 1):
                    yield cue, paid, sign
    elif phase == "birth":
        for sign in (-1, 1):
            for cue in (-1, 1):
                yield cue, sign, sign
    else:
        # A signed turn can have scheduled either a new signed turn
        # (unchanged sign) or a gap of length one through five.
        for cue in (-1, 1):
            yield cue, phase, phase
        for length in range(1, 6):
            yield 0, 0, length


def shortest(event):
    """Minimize over legal offer paths, both initial signs, no displacement.

    Keep both controller rows, the shared energy and the physical offer
    phase. Delay the gap choice to the following turn. Its length is not
    sensed. Jump across each gap one blank at a time for unit edge costs.
    """
    child, parent = (tuple(map(int, event[k])) for k in ("code", "prior"))
    start = (0, 0, 64, "birth")
    queue = deque([start])
    seen = {start: None}
    while queue:
        node = queue.popleft()
        i, j, energy, phase = node
        if isinstance(phase, tuple):
            offers = [(0, 0, phase[0])]
        else:
            offers = _offers(phase, event["arm"])
        for cue, paid, next_phase in offers:
            if cue == 0:
                next_phase = "after" if next_phase == 1 else (next_phase - 1,)
            bit = 1 << (cue + 1)
            if (child[i] ^ parent[j]) & bit:
                path = [[cue, paid]]
                while seen[node]:
                    node, edge = seen[node]
                    path.append(edge)
                return path[::-1]
            d = -1
            if child[i] & bit:
                d = 6 if paid == cue and cue else -10
            updated = energy + d
            if updated <= 0:
                continue
            if updated >= 128:
                updated -= 64
            k = 10 + 2 * cue + int(d > 0)
            target = child[k + 6*i], parent[k + 6*j], updated, next_phase
            if target not in seen:
                seen[target] = node, [cue, paid]
                queue.append(target)
    return None

def _product(event, *, free):
    """Independent lower bound. Remove energy death and allow unit blank steps."""
    a, b = (tuple(map(int, event[k])) for k in ("code", "prior"))
    # Blank count -1 means no signed offer yet. A zero sign means that
    # either sign may pay next. Immediately after a shock-eligible offer
    # the underlying sign is unconstrained, even given the paid sign.
    start = (0, 0, -1, 0)
    keys = [start]
    paths = {start: []}
    for key in keys:
        left, right, gap, sign = key
        inputs = []
        if gap != -1 and (free or gap < 5):
            inputs.append((0, 0, min(5, gap + 1), 0))
        for cue in (-1, 1):
            for paid in (-1, 1):
                if not free and sign and sign != paid:
                    continue
                new = 0 if event["arm"] and gap > 0 else paid
                inputs.append((cue, paid, 0, new))
        for cue, paid, count, new in inputs:
            take = (a[left] >> (cue + 1)) & 1
            if take != (b[right] >> (cue + 1)) & 1:
                return paths[key] + [[cue, paid]]
            ix = 8 + 2*(cue + 1) + int(take and cue != 0 and cue == paid)
            follow = a[ix + 6*left], b[ix + 6*right], count, new
            if follow not in paths:
                paths[follow] = paths[key] + [[cue, paid]]
                keys.append(follow)
    return None


def opportunity(event):
    """Check each result twice. A mismatch or unsupported bound leaves the inference open."""
    from .native import require
    legal = shortest(event)
    relaxed = _product(event, free=False)
    require(len(legal or []) == len(relaxed or []), "INCONCLUSIVE_WITNESS_BOUND")
    if legal is None:
        broad = _product(event, free=True)
        require(broad is not None, "MISSING_RULE_CHANGE")
        return dict(category="outside_offer_rules", abstract_witness=broad)
    if len(legal) > event["decisions"]:
        category = "too_few_turns"
    else:
        category = "long_enough"
    return dict(category=category, shortest=legal)
