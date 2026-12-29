"""Join existing public D4 observations. Never initiate a campaign."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path

HERE = Path(__file__).parent
PINS = {'audit.json': 'a689939114d56a971eeddd4bf0ed6ba0f4c2e52288a08c3f1db427c262e42286',
        'signed.csv': '89f84f9a166ccbf0541366fbb31b7a590de7bf749016a81aa430a9d9e1c133c7',
        'subjects.csv': '4b130d7d0920324bb30b82ef7bfbe5a31d4969fe99b6ba8990e9e1fdc125ef71'}
STAGES = ('unexposed', 'no_value', 'value_only', 'sign_only', 'score_only', 'action')
TRACK = ('opportunities', 'raw_state', 'signs', 'private_scores', 'private_choice')
PROBES = TRACK + ('current_choice', 'joint_choice')
ARMS = ('latest', 'harm')
TRIALS = ('intact', 'sham', *ARMS, 'movement')
HEADER = ['origin', 'arm', *PROBES, 'survived', 'living_energy',
          'latest', 'latest_alive', 'latest_energy', 'harm', 'harm_alive', 'harm_energy']


def check(test, why):
    if not test:
        raise ValueError(why)


def parse(text):
    return [{k: v if k in ('arm', 'trial') else int(v) for k, v in row.items()}
            for row in csv.DictReader(io.StringIO(text))]


def stage(r):
    path = [r[field] for field in TRACK]
    check(path == sorted(path, reverse=True) and path[-1] >= 0, 'non-nested probe')
    return STAGES[sum(x > 0 for x in path)]


def key(r):
    return tuple(r[k] for k in ('seed', 'arm', 'slot', 'uid'))


def join(signed, subjects):
    index = defaultdict(dict)
    for r in subjects:
        trials = index[key(r)]
        check(r['trial'] not in trials, 'duplicate trial')
        trials[r['trial']] = r
    check(len(signed) == len(index) == len(set(map(key, signed))) == 624, 'subject count')
    check(set(map(key, signed)) == set(index), 'subject mismatch')
    labels = {x: j for j, x in enumerate(sorted(set(r['seed'] for r in signed)), 1)}
    records = []
    for s in signed:
        trials = index[key(s)]
        check(set(trials) == set(TRIALS), 'trial membership')
        a, b = trials['intact'], trials['sham']
        check(all(a[k] == b[k] for k in a if k != 'trial'), 'sham mismatch')
        check(all(x['living_energy'] == x['energy'] * x['alive'] for x in trials.values()), 'mortality')
        changed = {k: int(v['first_change'] >= 0) for k, v in trials.items()}
        check(not changed['movement'] and s['first_changes'] == sum(changed.values()), 'change totals')
        check(s['decisions'] == sum(r['ticks'] for r in trials.values()), 'decision count')
        check(all(v['alive'] == a['alive'] and v['living_energy'] == a['living_energy']
                  for k, v in trials.items() if not changed[k]), 'equal paths')
        row = dict(origin=labels[s['seed']], arm=s['arm'], survived=a['alive'],
                   living_energy=a['living_energy'], **{k: s[k] for k in PROBES})
        for k in ARMS:
            row[k] = changed[k]
            row[k+'_alive'] = a['alive'] - trials[k]['alive']
            row[k+'_energy'] = a['living_energy'] - trials[k]['living_energy']
        records.append(row)
    return records


def published(rows, audit):
    check({r['arm'] for r in rows} == set(audit), 'arm membership')
    for arm, prior in audit.items():
        cell = [r for r in rows if r['arm'] == arm]
        check(len(cell) == prior['sample'] and len({r['origin'] for r in cell}) == prior['origins'],
              'coverage')
        check({k: sum(r[k] for r in cell) for k in PROBES} == prior['probes'], 'probes')
        for trial, values in prior['trials'].items():
            check(sum(r[trial] for r in cell if trial in ARMS) == values['changed'], 'path changes')
            for field, column in (('alive', 'survived'), ('energy', 'living_energy')):
                delta = [r[trial+'_'+field] if trial in ARMS else 0 for r in cell]
                actual = 'alive' if field == 'alive' else 'living_energy'
                check(sum(r[column] for r in cell) - sum(delta) == values[actual], 'trial total')
                check(dict(higher=sum(x < 0 for x in delta), lower=sum(x > 0 for x in delta),
                           tied=delta.count(0), total=-sum(delta)) == values[field+'_delta'], 'direction')


def compact(source):
    inputs = {}
    for name, digest in PINS.items():
        raw = (source / name).read_bytes()
        check(hashlib.sha256(raw).hexdigest() == digest, 'D4 source mismatch')
        inputs[name] = raw.decode('utf-8')
    records = join(parse(inputs['signed.csv']), parse(inputs['subjects.csv']))
    published(records, json.loads(inputs['audit.json']))
    stream = io.StringIO()
    writer = csv.DictWriter(stream, HEADER, lineterminator='\n')
    writer.writeheader()
    writer.writerows(records)
    return stream.getvalue().encode()


def delta(values):
    return dict(gain=sum(x > 0 for x in values), loss=sum(x < 0 for x in values),
                tied=values.count(0), total=sum(values))


def group(rows):
    out = dict(subjects=len(rows), origins=len({r['origin'] for r in rows}),
               opportunities=sum(r['opportunities'] for r in rows))
    for k in ('private_choice', 'current_choice', 'joint_choice', *ARMS):
        out[k] = sum(r[k] > 0 for r in rows)
    out['both_paths'] = sum(r['latest'] and r['harm'] for r in rows)
    for k in ARMS:
        out[k+'_no_probe_hit'] = sum(r[k] and r['private_choice'] == 0 for r in rows)
        for field in ('alive', 'energy'):
            col = k+'_'+field
            out[col] = delta([r[col] for r in rows])
    return out


def report(raw):
    rows = parse(raw.decode('utf-8'))
    founders = sorted({r['origin'] for r in rows})
    check(len(rows) == 624 and founders == list(range(1, 42)), 'lost subjects')
    check(set(Counter((r['origin'], r['arm']) for r in rows).values()) == {8}, 'arm sizes')
    total = group(rows)
    check(total['latest'] == 55 and total['harm'] == 11 and total['opportunities'] == 3201, 'main totals')
    check(sum(r['private_choice'] for r in rows) == 4, 'probe changes')
    partition = {s: group([r for r in rows if stage(r) == s]) for s in STAGES}
    per = [group([r for r in rows if r['origin'] == i]) for i in founders]
    omitted = {}
    for name in ('latest_energy', 'harm_energy', 'latest_alive', 'harm_alive'):
        values = [total[name]['total'] - r[name]['total'] for r in per]
        omitted[name] = [min(values), max(values)]
    return dict(sha256=hashlib.sha256(raw).hexdigest(), source=PINS, total=total,
                observed=group([r for r in rows if r['opportunities']]), stages=partition,
                origins=per, omission=omitted, majority=2 * total['latest_no_probe_hit'] > total['latest'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, help='pinned D4 individuals directory')
    parser.add_argument('--record', action='store_true')
    args = parser.parse_args()
    file = HERE / 'joined.csv'
    path = HERE / 'results.json'
    data = compact(args.source) if args.source else file.read_bytes()
    result = report(data)
    if args.record:
        check(args.source and not file.exists() and not path.exists(), 'need new outputs and pinned source')
        file.write_bytes(data)
        path.write_text(json.dumps(result, indent=2) + '\n')
    check(file.read_bytes() == data and json.loads(path.read_text()) == result, 'replay mismatch')
    for key, g in [('total', result['total']), ('observed', result['observed']), *result['stages'].items()]:
        print(key, *[g[k] for k in ('subjects', 'origins', 'opportunities', 'current_choice',
                                     'joint_choice', 'latest', 'harm', 'both_paths')])
    print(result['omission'])


if __name__ == '__main__':
    main()
