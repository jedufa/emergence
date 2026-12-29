"""Link prior first-change observations to two-sided population absences."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from .. import history as h
from ...... import measure as m

HERE = Path(__file__).resolve().parent
check, digest = h.check, h.w.digest
CUTS = (6, 12, 24, 64, 83)
PIN = '9ad2006c20aea2f7c468bcb0281bb7397e82f4e860327dc91f852d86bfa54763'


def length(interval):
    born, end = interval
    return min(end, h.STOP)-born


def observe(record, directory):
    name = str(m.FOCUS)
    proof = json.loads((m.HERE/'summary.json').read_bytes())
    for mode in m.n.d5.MODES:
        check((directory/mode/'sources').read_text().strip() == proof['sources'][mode], 'build')
    raw = m.first.paired(directory, name+'.forks')
    previous = proof['archives'][name]
    check(PIN == digest(raw) == previous['sha256'], 'parentage digest')
    row, = [r for r in m.n.d5.assignments() if str(r['seed']) == name]
    counts, events = m.split(raw, row, previous['coverage'])
    check(counts._asdict() == previous['coverage'], 'archived counts')
    newborn = [s for u, s in record.intervals.items() if u >= record.archive['first_child']]
    check(len(newborn) == counts.born and sum(map(length, newborn)) == counts.decisions and
          sum(length(s) > 0 for s in newborn) == counts.acted, 'lifetime coverage')
    gross, strict = 0, []
    for e in events:
        gross += 1
        if not (e.lead and e.gap and m.delay(e) >= 6):
            continue
        interval = record.intervals[e.uid]
        check(interval[0] == e.tick-e.choice and e.choice <= length(interval), 'choice timing')
        strict.append(e)
    check(gross == counts.switched, 'switch count')
    for threshold in m.CUTS[1:]:
        rows = [e for e in strict if m.delay(e) >= threshold]
        baseline = proof['focus'][str(threshold)]
        for label in ('changed', 'actual_parent', 'copy_parent'):
            observed = [e for e in rows if label == 'changed' or m.effect(e) == label]
            check(len(observed) == baseline[label]['probes'] and
                  len({e.uid for e in observed}) == baseline[label]['actors'] and
                  len({(e.uid, e.tick) for e in observed}) == baseline[label]['events'],
                  'parentage totals')
    return strict


def segments(record, tokens, include_entry=False):
    """Use complete intervals, retaining only observed post-entry lives as witnesses."""
    spans, members = h.verify(record, tokens)
    groups = []
    for key, series in spans.items():
        if len(series) < 2 or (series[0][0] == h.START) != include_entry:
            continue
        ids = sorted(members[key], key=lambda u: record.intervals[u])
        parts, j = [], 0
        for start, end in series:
            births = {}
            while j < len(ids) and record.intervals[ids[j]][0] < end:
                uid = ids[j]
                born, death = record.intervals[uid]
                check(start <= born < death <= end, 'interval ownership')
                if born > h.START:
                    births[uid] = born == start
                j += 1
            parts.append((start, end, births))
        check(j == len(ids), 'missing actor')
        groups.append(parts)
    return groups


def side(record, part, index, delay):
    a, b, newborns = part
    rows = [e for uid in newborns for e in index.get(uid, ())]
    eligible = any(length(record.intervals[u]) >= delay+3 for u in newborns)
    check(not rows or eligible, 'unsupported delay')
    return dict(possible=eligible, fresh={e.uid for e in rows if newborns[e.uid]},
                events={(e.uid, e.tick) for e in rows},
                actions={(e.act, e.alt) for e in rows},
                roles={m.effect(e) for e in rows if m.effect(e)},
                longest=max((m.delay(e) for e in rows), default=-1))


def count(record, groups, rows, delay):
    index = defaultdict(list)
    for e in rows:
        if m.delay(e) >= delay:
            index[e.uid].append(e)
    tally = defaultdict(set)
    labels = ('opportunity', 'before', 'after', 'both', 'first_birth_after',
              'both_first_birth_after', 'same_transition', 'actual_before', 'actual_after',
              'copy_before', 'copy_after', 'both_with_parent_effect')
    matched, affected, returned = set(), set(), set()
    gaps, longest_gap, longest_common = 0, None, None
    for group, parts in enumerate(groups):
        info = [side(record, part, index, delay) for part in parts]
        for j, (left, right) in enumerate(zip(info, info[1:])):
            gaps += 1
            pre, post = bool(left['events']), bool(right['events'])
            both = pre and post
            flags = (left['possible'] and right['possible'], pre, post, both, right['fresh'],
                     both and right['fresh'], left['actions'] & right['actions'],
                     'actual_parent' in left['roles'], 'actual_parent' in right['roles'],
                     'copy_parent' in left['roles'], 'copy_parent' in right['roles'],
                     both and (left['roles'] or right['roles']))
            for label, yes in zip(labels, flags, strict=True):
                if yes:
                    tally[label].add((group, j))
            affected.update(left['events'] | right['events'])
            returned.update(right['events'])
            if both:
                matched.update(left['events'] | right['events'])
                gap = parts[j+1][0]-parts[j][1]
                longest_gap = max(longest_gap or 0, gap)
                longest_common = max(longest_common or 0, min(left['longest'], right['longest']))
    return dict(gaps=gaps, types=len(groups), decisions=len(affected),
                post_gap_decisions=len(returned), both_side_decisions=len(matched),
                max_gap_if_both=longest_gap, max_shared_delay=longest_common,
                counts={k:dict(gaps=len(tally[k]), types=len({g for g, j in tally[k]})) for k in labels})


def analyze(record, strict):
    output = dict(plan=digest((HERE/'PLAN.md').read_bytes()), archive=PIN)
    for name, tokens, entry, totals in [('pair', record.types, False, (249,532)),
                                        ('response', record.signatures, False, (217,493)),
                                        ('entry', record.types, True, (29,61))]:
        groups = segments(record, tokens, entry)
        check((len(groups), sum(len(x)-1 for x in groups)) == totals, 'gap coverage')
        output[name] = {str(d):count(record, groups, strict, d) for d in CUTS}
    return output


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('work', 'observations', 'parentage'):
        cli.add_argument('--'+name, type=Path, required=True)
    cli.add_argument('--record', type=Path)
    args = cli.parse_args()
    record = h.load(args.work, args.observations)
    findings = analyze(record, observe(record, args.parentage))
    raw = (json.dumps(findings, indent=2, sort_keys=True)+'\n').encode()
    if args.record:
        with args.record.open('xb') as f:
            f.write(raw)
    else:
        check(raw == (HERE/'results.json').read_bytes(), 'functional recurrence drift')
    for d, section in findings['pair'].items():
        print(d, section['counts']['both'])
