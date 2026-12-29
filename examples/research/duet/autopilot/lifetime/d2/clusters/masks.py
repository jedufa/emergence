"""Average every placement using integer prefix masses and suffix counts."""
from collections import Counter, defaultdict
from functools import lru_cache
import json
from math import comb
from pathlib import Path

from ..noisy import ledger as l

n, check = l.n, l.check
HERE = Path(__file__).parent
LAWS = {'independent': (1, None), 'paired': (2, None),
        'eight': (1, 8), 'four_pairs': (2, 4)}


def paths(length, width, count):
    if length <= 0 or length % 2 or width not in (1, 2):
        raise ValueError('require whole pairs')
    units = length // width
    if count is not None and not 0 <= count <= units:
        raise ValueError('invalid flip count')

    @lru_cache(None)
    def suffix(t, used):
        # The second offer in a pair has no independent draw under width two.
        left = (length - t) // width
        if count is None:
            return 8**left
        if 0 <= count - used <= left:
            return comb(left, count - used)
        return 0

    @lru_cache(None)
    def transitions(t, used, pending):
        if width == 2 and t % 2:
            return ((pending, used, 1, suffix(t + 1, used)),)
        rows = []
        for flip in range(2):
            new = used if count is None else used + flip
            multiplicity = 7 if count is None and not flip else 1
            rest = suffix(t + 1, new)
            if rest:
                rows.append((flip, new, multiplicity, rest))
        check(sum(m * s for _, _, m, s in rows) == suffix(t, used), 'mass lost')
        return tuple(rows)
    return suffix(0, 0), transitions


def solve(person, costs, cues, first, table, width, count):
    """Expand live prefixes only. Charge terminal actions for every possible suffix."""
    length = len(cues)
    den, transitions = paths(length, width, count)
    check(first in (-1, 1) and set(cues) <= {-1, 1}, 'unsigned cue')
    check(len(costs) >= length and person['uptake'] == 6, 'unsupported input')
    start = person['energy']
    # Preserve the pending flip and whether the first offer was sampled in a pair.
    live = {(start, 1, 0, 0, 0): 1}
    totals = Counter(den=den)
    costs_paid = terminal = dead = 0
    for t, cue in enumerate(cues):
        fee, _, remaining = costs[t]
        check(0 <= fee < 5, 'gain sign can change')
        viable = remaining > 0 and person['age'] + t + 1 <= person['lifespan']
        target = -first if 20 <= t < 40 else first
        latent = cue == target
        after = defaultdict(int)
        exposed = realized = matched = taken = net = tracked = followed = 0
        for (balance, w, used, pending, probe), mass in live.items():
            gather = int(w * cue > 0)
            for flip, new, weight, suffix in transitions(t, used, pending):
                good = latent ^ flip
                delta = (12 * good - 7) * gather - fee
                a = balance + delta
                prefix = mass * weight
                whole = prefix * suffix
                exposed += whole
                net += whole * delta
                matched += (gather == latent) * whole
                realized += (gather == good) * whole
                taken += gather * whole
                if probe:
                    tracked += whole
                    followed += (gather == good) * whole
                if a <= 0 or not viable:
                    terminal += whole * (a - start)
                    dead += whole
                    continue
                state = cue * table[2 * (abs(w) - 1) + (delta > 0)] if gather else w
                keep = width == 2 and not t % 2
                after[a, state, new, flip if keep else 0, gather if keep else 0] += prefix
        check(exposed == den - totals['deaths'], 'live path mass')
        live = after
        side = 'second_' if t % 2 else 'first_'
        totals.update({side + 'net': net, side + 'latent': matched, side + 'realized': realized,
                       side + 'live': exposed, side + 'gathers': taken, 'probes': tracked,
                       'followed': followed})
        costs_paid += net
        totals['deaths'] = dead
    check(sum(live.values()) + dead == den, 'terminal path mass')
    check(terminal + sum((a - start) * m for (a, *_), m in live.items()) == costs_paid,
          'net disagrees with final balances')
    if len(table) == 2 and table == [-1, 1] and width == 2:
        check(totals['probes'] == totals['followed'], 'paired identity')
    totals['net'] = costs_paid
    return totals


def report():
    tables = n.selection()
    bodies = list(map(json.loads, (n.base.ref.HERE/'data/8.jsonl').read_text().splitlines()))
    check(len(bodies) == 4, 'body set')
    results = {}
    for law, (width, count) in LAWS.items():
        by_rule = {}
        for arm in ('k1', 'k2'):
            total = Counter()
            tapes = []
            for index in range(8):
                cues = [x for x, _, _ in n.schedule('independent', index)]
                check(cues == [x for x, _, _ in n.schedule('burst', index)], 'cues differ')
                net = 0
                for body in bodies:
                    for sign in (-1, 1):
                        row = solve(body['person'], l.environment(body), cues, sign,
                                    tables[arm], width, count)
                        total.update(row)
                        net += row['net']
                tapes.append(net)
            check(sum(tapes) == total['net'], 'tape net')
            by_rule[arm] = dict(sorted(total.items()), nets_by_tape=tapes)
            print(law, arm, round(total['net'] / total['den'], 6), flush=True)
        check(by_rule['k1']['den'] == by_rule['k2']['den'], 'unequal weights')
        results[law] = by_rule
    return results
