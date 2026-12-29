"""Recurrence and action contrasts on the physical family tree."""
import argparse
from collections import Counter
import csv
from functools import lru_cache
import json
from pathlib import Path

from .. import mechanism, run as r
from ...pairing.persistence.run import ancestry, chain, pair_key

HERE = Path(__file__).resolve().parent
check = r.check
TESTS = ('ordinary', 'response', 'joint', 'identical')


def sparse(pair, trace, edit):
    """Cold start and independent recurrence for the two copies."""
    rows = r.decode(pair)
    h = (0,)*len(rows)
    g = h
    own = between = 0
    for t, (winner, value, base) in enumerate(trace, 1):
        a, u, _ = r.score(rows, h, base)
        b, v, _ = r.score(rows, g, base)
        if winner != u and not own:
            own = t
        if u != v and not between:
            between = t
        if t < len(trace):
            h = r.update(rows, h, value)
            g = r.update(rows, g, value-8 if t == edit else value)
    return own, between, u, v, mechanism.margin(a), mechanism.margin(b)


def dense(pair, trace, edit):
    """Reconstruct the two action lists separately from dense coefficients."""
    genes, starts = r.source.model(pair)

    def simulate(change):
        state = [0]*len(starts)
        wins = []
        for j, (_, value, ordinary) in enumerate(trace):
            scores = [x+96*sum(r.source.e.sign(h)*genes[k+2+i]
                              for k, h in zip(starts, state, strict=True))
                      for i, x in enumerate(ordinary)]
            wins.append(max(range(7), key=scores.__getitem__))
            if j+1 < len(trace):
                state = r.source.e.next_hidden(genes, state, value-(8 if change and j+1==edit else 0))
        margin = max(scores)-max(x for i, x in enumerate(scores) if i != wins[-1])
        return wins, margin

    def first(a, b):
        return next((j for j, (x, y) in enumerate(zip(a, b, strict=True), 1) if x != y), 0)

    a, left = simulate(False)
    b, right = simulate(True)
    return first(a, [x[0] for x in trace]), first(a, b), a[-1], b[-1], left, right


def classify(out, length, actions, same):
    own, between, u, v, left, right = out
    response = between == length and (u, v) == actions and min(left, right) > 0
    return dict(first_ordinary=own, first_between=between,
                winner=u, altered=v, margin=left, altered_margin=right,
                ordinary=not own, response=response, joint=not own and response,
                identical=same)


def pool(ids, keys, assay):
    groups = {}
    counts = Counter(keys[i] for i in ids)
    for unit, tally in (('individuals', counts), ('pairs', dict.fromkeys(counts, 1))):
        groups[unit] = dict(total=sum(tally.values()))
        for name in TESTS:
            groups[unit][name] = sum(v for k,v in tally.items() if assay(k)[name])
    return groups


def family(uid, pair, history, data, pairs, donor):
    edit, target = mechanism.CASES[uid]
    trace = history[:target]
    child = pair_key(pair)
    keys = {i: pair_key(p) for i, p in pairs.items()}
    check(len(trace) == target and keys[uid] == child and 1 <= edit < target, "identity")
    check(trace[edit-1][1]-8 == trace[edit][1] > 0, "edit")
    reference = sparse(child, trace, edit)
    check(reference[:2] == (0, target) and min(reference[-2:]) > 0, "reference")
    acts = reference[2:4]

    @lru_cache(maxsize=None)
    def assay(key):
        out = sparse(key, trace, edit)
        check(out == dense(key, trace, edit), "replay disagreement")
        check(not out[1] or out[1] > edit, "early change")
        return classify(out, target, acts, key == child)

    entries = [i for i, _, _ in data['entry']]
    earlier = range(data['first_child'], uid)
    lines = [chain(pairs, donor, 2*uid+s) for s in (0, 1)]
    parents = [line[1]//2 for line in lines]
    check(all(assay(child)[x] for x in TESTS), "reference mismatch")
    alternatives = []
    for a in range(2):
        for b in range(2):
            key = pair_key((pairs[parents[0]][a], pairs[parents[1]][b]))
            true = (a, b) == tuple(line[1]%2 for line in lines)
            check(not true or child == key, "wrong combination")
            alternatives.append(dict(a=a,b=b,actual=true,**assay(key)))
    report = dict(uid=uid, edit=edit, target=target, child=assay(child),
                  parents=[dict(uid=i,**assay(keys[i])) for i in parents],
                  donations=alternatives, entry=pool(entries, keys, assay),
                  previous=pool(earlier, keys, assay))
    earliest = next((i for i in earlier if assay(keys[i])['joint']), None)
    if earliest is not None:
        report['earliest_joint_birth'] = dict(uid=earliest,
            on_lines=[any(c//2 == earliest for c in line) for line in lines],
            **assay(keys[earliest]))
    rows = []
    report['lines'] = []
    for side, line in enumerate(lines):
        part = []
        for generation, code in enumerate(line):
            i, strand = divmod(code, 2)
            part.append(dict(child=uid, side=side, distance=generation, uid=i,
                             strand=strand, **assay(keys[i])))
        rows.extend(part)
        spans = {key: next((j for j, d in enumerate(part) if not d[key]), len(part))-1
                 for key in TESTS}
        report['lines'].append(dict(depth=len(line)-1, successive=spans,
            matching_ancestors={k:sum(d[k] for d in part[1:]) for k in TESTS}))
    report['distinct_replays'] = assay.cache_info().currsize
    return report, rows


def generate():
    data = json.loads(r.source.SOURCE.read_bytes())
    pairs, donor = ancestry(data)
    plans = mechanism.CASES
    cases, paths = [], []
    for uid, pair, trace in r.histories():
        if uid in plans:
            record, rows = family(uid, pair, trace, data, pairs, donor)
            cases.append(record)
            paths.extend(rows)
    check([x['uid'] for x in cases] == sorted(plans), "coverage")
    with (r.HERE.parent/'pairing'/'members.csv').open() as f:
        control = {int(x['uid']): x for x in csv.DictReader(f)}
    for record in cases:
        for i, who in enumerate(record['parents']):
            x = control[record['uid']]
            side = 'ab'[i]
            ref = int(x['first_'+side])
            check(who['uid'] == int(x['parent_'+side]) and
                  who['first_ordinary'] == (ref if ref <= record['target'] else 0),
                  "parent comparison")
    table = r.source.table(paths)
    result = dict(protocol="duet.retention.families.v1", seed=data['seed'],
                  source=r.source.e.digest(r.source.SOURCE.read_bytes()),
                  plan=r.source.e.digest((HERE/'PLAN.md').read_bytes()),
                  paths=r.source.e.digest(table), cases=cases)
    return {'paths.csv':table, 'results.json':(json.dumps(result, sort_keys=True, indent=2)+'\n').encode()}


def verify(record=False):
    for name, body in generate().items():
        if record:
            with (HERE/name).open('xb') as f:
                f.write(body)
        check(body == (HERE/name).read_bytes(), "drift "+name)
    print("Both families verified")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record',action='store_true',help='write absent results once')
    verify(parser.parse_args().record)
