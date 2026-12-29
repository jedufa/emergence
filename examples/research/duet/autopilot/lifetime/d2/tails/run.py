"""Analyze detached W32 decisions after shared energy updates. No world dispatch."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from examples.research.duet.autopilot.lifetime.d2.value import run as v

HERE = Path(__file__).resolve().parent
n, e, s, check = v.n, v.e, v.s, v.check
DEPTHS = (0, 1, 2, 4, 8, 16)
ARMS = ('switch', 'scrambled')
STAGES = ('contexts', 'hidden', 'sign', 'scores', 'changed', 'strict')


def advance(state, readings, genes):
    for reading in readings:
        state = e.next_hidden(genes, state, reading)
    return state


def choices(step, altered, motors):
    """Hold the recipient's seven non-memory contributions exactly fixed."""
    before = step['scores']
    delta = [e.sign(y)-e.sign(x) for x, y in zip(step['hidden'], altered, strict=True)]
    after = before.copy()
    for change, row in zip(delta, motors, strict=True):
        if change:
            for j, weight in enumerate(row):
                after[j] += 96*change*weight
    tied = any(x.count(max(x)) > 1 for x in (before, after))
    return after, any(delta), tied


def cross(recipient, donor, t, k, genes):
    """Shift the substitution k updates back. No alternate action is executed."""
    if not k:
        return donor[t]['hidden']
    start = t-k
    h = donor[start]['hidden']
    if h == recipient[start]['hidden']:
        return recipient[t]['hidden']  # Actual trace already checked at every update.
    return advance(h, (row['after'] for row in recipient[start:t]), genes)


def isolated(genes, width):
    """Rows driven directly by energy with a negative self-edge and no other input."""
    for i, start in enumerate(e.late.p.OFFSETS[:width]):
        if (genes[start] and genes[start+9+2*i] < 0 and
                all(genes[start+9+2*j] == 0 for j in range(i))):
            yield i


def dissect(step, state, motors, indices, changed_to):
    """Exploratory readout edits only, leaving recurrent acquisition untouched."""
    original = step['hidden']
    votes = [x if j in indices else y for j,(x,y) in enumerate(zip(state, original, strict=True))]
    other = [y if j in indices else x for j,(x,y) in enumerate(zip(state, original, strict=True))]
    a = s.winner(choices(step, votes, motors)[0])
    b = s.winner(choices(step, other, motors)[0])
    return dict(alternating_sufficient=int(a == changed_to),
                alternating_necessary=int(b == step['action']),
                alternating_both=int(a == changed_to and b == step['action']))


def verify_example(left, right, t, indices, first):
    """Post hoc check of the only naturally matched changed switched decision."""
    a, b = left[t], right[t]
    check(3 <= t < first and all(left[t-i]['after'] == right[t-i]['after']
                                 for i in (1, 2, 3)), 'shared ending')
    check({a['action'], b['action']} == {0, 6}, 'attack attempt or rest')
    check(a['scores'][:6] == b['scores'][:6] and abs(a['scores'][6]-b['scores'][6]) == 192,
          'score separation')
    check(indices == {0} and a['hidden'][0]*b['hidden'][0] < 0, 'alternating sign')
    for path in (left, right):
        check(all(path[i+1]['hidden'][0] == -path[i]['hidden'][0]-path[i]['after']
                  for i in range(t)), 'alternating updates')


def direction(rows, left, right, person, policy, windows, arm):
    weights, motors, genes = policy
    indices = set(isolated(genes, len(motors)))
    for t, (a, b) in enumerate(zip(left, right)):
        check(a['good'] != b['good'] and a['cue'] == b['cue'], 'opposite mappings')
        _, other, _ = s.readout(weights, motors, a, b)
        direct = list(other[s.SCENTS.index(s.effective(a)[8])])
        direct_change = s.winner(direct) != a['action']
        for k in DEPTHS:
            if k > t:
                break
            state = cross(left, right, t, k, genes)
            scores, sign, tied = choices(a, state, motors)
            action = s.winner(scores)
            effect = v.effect(a['action'], action, a['good'], person['uptake'], tied)
            changed = effect['changed']
            effect.update(hidden=int(a['hidden'] != state), sign=int(sign),
                          scores=int(a['scores'] != scores), strict=int(changed and not tied))
            if changed:
                effect.update(dissect(a, state, motors, indices, action))
            if k == 0:
                check(scores == direct, 'immediate score mismatch')
            if k == 2:
                tail = [row['after'] for row in left[t-2:t]]
                check(advance(left[t-2]['hidden'], tail, genes) == a['hidden'], 'sham')
                check(cross(left, left, t, 2, genes) == a['hidden'], 'identity')
                effect.update(direct=int(direct_change), retained=int(changed and direct_change),
                              lost=int(direct_change and not changed),
                              new=int(changed and not direct_change))
                if tail == [row['after'] for row in right[t-2:t]]:
                    check(state == b['hidden'] and scores == direct, 'natural history')
                    depth = v.match(a, b)
                    if depth:
                        check(scores == b['scores'] and action == b['action'], 'natural winner')
                        rows['matched'].update(effect)
                    if depth == 2:
                        rows['physical'].update(effect)
                        if changed and arm == 'switch':
                            verify_example(left, right, t, indices, windows[0])
                for j, start in enumerate(windows, 1):
                    if start <= t < start+16:
                        rows['window'+str(j)].update(effect)
            rows[str(k)].update(effect)


def summarize(people):
    out = {}
    for key in [*map(str, DEPTHS), 'matched', 'physical', 'window1', 'window2']:
        total, heads = Counter(), Counter()
        for person in people:
            row = person[key]
            total.update(row)
            heads.update({k: int(row[k] > 0) for k in STAGES})
            heads.update(alternating_both=int(row['alternating_both'] > 0))
            heads.update(positive=int(row['net_hits'] > 0), negative=int(row['net_hits'] < 0))
        out[key] = dict(total=total, people=heads)
    return out


def recover(work):
    selected, traces, _ = n.historical(work)
    people = {arm: [] for arm in ARMS}
    for archive, stocks in n.recordings(work, selected, traces):
        person = stocks['abundant']['person']
        if person is not None:
            policy = s.policy(archive, person)
            first, second, _, _ = e.schedule(archive['seed'])
            for arm in ARMS:
                people[arm].append(defaultdict(Counter))
        for record in stocks.values():
            check(record['person'] == person, 'changed subject')
            branches = e.audit(record, archive)
            if person is None:
                continue
            for arm in ARMS:
                for sign in (-1, 1):
                    direction(people[arm][-1], branches[sign, arm], branches[-sign, arm],
                              person, policy, (first, first+second), arm)
    return dict(sampled=len(selected), entrants=len(people['switch']),
                plan_sha256=sha256((HERE/'PLAN.md').read_bytes()).hexdigest(),
                rows={k: summarize(rows) for k, rows in people.items()})


def validate(report):
    check(report['sampled'] == 128 and report['entrants'] == 126, 'historical census')
    check(report['plan_sha256'] == sha256((HERE/'PLAN.md').read_bytes()).hexdigest(), 'plan drift')
    baseline = json.loads((v.HERE/'results.json').read_bytes())
    v.validate(baseline)
    check(set(report['rows']) == set(ARMS), 'treatments')
    check(report['rows']['switch']['physical']['total']['changed'] == 2, 'unique example')
    for arm, rows in report['rows'].items():
        check(set(rows) == set(map(str, DEPTHS)) | {'matched', 'physical', 'window1', 'window2'},
              'incomplete depth panel')
        old = baseline['rows'][arm]['all']['total']
        check(all(rows['0']['total'][k] == old[k] for k in v.FIELDS), 'direct controls')
        check(rows['0']['people']['changed'] == old['people_changed'], 'control subjects')
        for key, entry in rows.items():
            total, people = entry['total'], entry['people']
            for row in (total, people):
                for left, right in zip(STAGES, STAGES[1:]):
                    check(row[left] >= row[right] >= 0, 'stage counts')
            check(0 <= total.get('alternating_both', 0) <= total.get('alternating_sufficient', 0)
                  <= total['changed'] and total.get('alternating_both', 0)
                  <= total.get('alternating_necessary', 0) <= total['changed'], 'row tests')
            check(0 <= people['alternating_both'] <= min(people['changed'],
                  total.get('alternating_both', 0)), 'row subjects')
            check(people['contexts'] <= report['entrants'] and all(
                people[k] <= total[k] for k in STAGES), 'subject totals')
            check(people['positive'] + people['negative'] <= people['changed'], 'subject utility')
            check(total['contexts']%2 == 0 and
                  total['changed'] == total['better']+total['worse']+total['neutral'] ==
                  total['tied_change']+total['strict'], 'choice counts')
            check(total['net_hits'] == total['better']-total['worse'] ==
                  total['factual_hits']-total['crossed_hits'], 'hit counts')
            if key == '2' or not key.isdigit():
                check(total['retained']+total['new'] == total['changed'] and
                      total['retained']+total['lost'] == total['direct'], 'shared support')
        for key in ('matched','physical'):
            row = rows[key]['total']
            check(row['changed']%2 == 0 and not (row['lost'] or row['new']), 'natural pairs')
        for chain in (list(map(str, DEPTHS)), ['2','matched','physical']):
            for x, y in zip(chain, chain[1:]):
                check(rows[x]['total']['contexts'] >= rows[y]['total']['contexts'], 'nesting')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path)
    args = parser.parse_args()
    prior = json.loads((HERE/'results.json').read_bytes())
    validate(prior)
    if args.work:
        check(prior == recover(args.work), 'trace replay discrepancy')
    for arm, rows in prior['rows'].items():
        for key in ('0','2','matched','physical','window1','window2'):
            total = rows[key]['total']
            print(arm, key, *(total[k] for k in ('contexts','changed','strict','net_hits')))
