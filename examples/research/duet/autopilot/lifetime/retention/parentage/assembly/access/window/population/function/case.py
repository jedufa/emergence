"""Reconcile the two longest common delays with the carriers' own recorded inputs."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import tempfile

from . import run as f
from ...own import native as n

d, r, check = n.decisions, n.r, n.check
HERE = f.HERE


def strongest(groups, rows, types):
    index = defaultdict(list)
    for e in rows:
        index[e.uid].append(e)
    ranked = []
    def best(part):
        events = (e for uid in part[2] for e in index[uid])
        return min(events, key=lambda e:(-f.m.delay(e), e.tick, e.uid, e.start), default=None)
    for parts in groups:
        peaks = list(map(best, parts))
        for j, (left, right) in enumerate(zip(peaks, peaks[1:])):
            if left and right:
                a, b = parts[j][1], parts[j+1][0]
                check(a < b and types[left.uid] == types[right.uid], 'not the same type')
                rank = -min(f.m.delay(left), f.m.delay(right)), b, a, types[left.uid]
                ranked.append((rank, left, right))
    return min(ranked, key=lambda item:item[0])


def select(record, parentage):
    strict = f.observe(record, parentage)
    previous = json.loads((HERE/'results.json').read_bytes())
    check(f.analyze(record, strict) == previous, 'changed population comparison')
    groups = f.segments(record, record.types)
    rank, left, right = strongest(groups, strict, record.types)
    check(-rank[0] == previous['pair']['6']['max_shared_delay'], 'maximum mismatch')
    subjects = {left.uid, right.uid}
    children = defaultdict(list)
    for i, donors in enumerate(record.archive['donors'], record.archive['first_child']):
        for token in donors:
            if token//2 in subjects:
                children[token//2].append(i)
    group = n.cohort.Cohort(record.archive, record.pairs, subjects, {}, children)
    return group, rank[2], rank[1], left, right


def capture(group, folder, pins):
    folder = n.private_work(folder, empty=True)
    records = None
    for mode in n.observer.n.d5.MODES:
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            stamp, tape, births = n.observer.observe(Path(tmp), mode, group)
        check(stamp == pins['sources'][mode] and n.digest(births) == pins['births'],
              'archive bindings')
        if records is None:
            records = tape, births
        check(records == (tape, births), 'different lifetime records')
    meta = dict(pins, active=n.digest(tape))
    for name, body in [('active', tape), ('births', births), ('native.json', json.dumps(meta).encode())]:
        with (folder/name).open('xb') as stream:
            os.fchmod(stream.fileno(), 0o600)
            stream.write(body)


def changes(left, right, delta):
    a, b = d.best(left), d.best(right)
    p = d.best(tuple(x+v for x, v in zip(left, delta, strict=True)))
    q = d.best(tuple(x-v for x, v in zip(right, delta, strict=True)))
    return (a[0] != b[0] and (p[0], q[0]) == (b[0], a[0])
            and min(a[1], b[1], p[1], q[1]) > 0)


def explain(pair, e, trace, birth):
    rows, model = r.decode(pair), r.source.model(pair)
    i = e.start-1
    check((trace[i].energy, trace[i-1].energy) == (e.ordinary, e.stale), 'substitution')
    check(d.first_change(rows, model, trace, i, e.ordinary, len(trace)) == ('merged', None), 'sham')
    tag, hit = d.first_change(rows, model, trace, i, e.stale, len(trace))
    check(tag == 'changed' and d.strict(hit) and
          (hit['choice'], hit['before'], hit['after'], hit['margin'], hit['altered_margin'],
           hit['gap']) == (e.choice, e.act, e.alt, e.lead, e.gap, f.m.delay(e)), 'changed decision')
    state = trace[i].state
    for j in range(i, e.choice-1):
        state = r.update(rows, state, e.stale if j == i else trace[j].energy)
    factual = trace[e.choice-1]
    scores = d.dense_scores(model, state, factual.base)
    check(d.best(scores) == (e.alt, e.gap), 'edited winner')
    changed, passed = [], []
    total = [0]*7
    for j, (x, y, row) in enumerate(zip(factual.state, state, rows, strict=True), 1):
        if r.sign(x) != r.sign(y):
            changed.append(j)
            delta = [96*(r.sign(y)-r.sign(x))*w for w in row[2]]
            total = [a+b for a, b in zip(total, delta, strict=True)]
            if changes(factual.scores, scores, delta):
                passed.append(j)
    check(tuple(a+b for a,b in zip(factual.scores, total, strict=True)) == scores, 'row sum')
    return dict(born=birth, choices=len(trace), decision_tick=e.tick, effect=hit,
                width=len(rows), actual_scores=list(factual.scores), changed_scores=list(scores),
                changed_signs=changed, transfers=passed, parent=f.m.effect(e) or None)


def run(record, parentage, folder, generate):
    group, a, b, left, right = select(record, parentage)
    pins = json.loads((n.cohort.HERE/'summary.json').read_bytes())['native']
    if generate:
        capture(group, folder, pins)
    meta, born, lives = d.read(n.private_work(folder), group)
    check(meta == dict(pins, active=meta['active']), 'source or birth drift')
    for u in group.subjects:
        check(born[u] == record.intervals[u][0] and len(lives[u]) == f.length(record.intervals[u]),
              'exposure')
    check(left.tick <= a < b <= born[right.uid] and len(group.subjects) == 2, 'overlapping lives')
    p, q = (explain(group.pairs[e.uid], e, lives[e.uid], born[e.uid]) for e in (left, right))
    return dict(plan=n.digest((HERE/'CASE.md').read_bytes()), native=meta,
                disappearance=a, return_tick=b, gap=b-a, before=p, after=q,
                same_transition=(left.act,left.alt) == (right.act,right.alt),
                common_rows=sorted(set(p['transfers']) & set(q['transfers'])))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('work', 'observations', 'parentage', 'traces'):
        cli.add_argument('--'+name, type=Path, required=True)
    cli.add_argument('--capture', action='store_true')
    cli.add_argument('--record', type=Path)
    args = cli.parse_args()
    evidence = run(f.h.load(args.work, args.observations), args.parentage, args.traces, args.capture)
    raw = (json.dumps(evidence, sort_keys=True, indent=2)+'\n').encode()
    if args.record:
        with args.record.open('xb') as stream:
            stream.write(raw)
    else:
        check(raw == (HERE/'case.json').read_bytes(), 'two-sided witness drift')
    print('Same transition', evidence['same_transition'], 'common rows', evidence['common_rows'])
