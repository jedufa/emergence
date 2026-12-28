"""Reduce audited private multi-stock traces, or verify compact public receipts."""
import argparse
from collections import Counter
import csv
import io
import json
from pathlib import Path

from . import measure, native as n, scent, summary

DATA = n.HERE/'data'
check, digest = n.check, n.digest
SUBJECT = ('family seed status uid slot width age energy health lifespan uptake movement removed '
           'energy_band first second horizon alternate trace_sha256').split()


def table(rows):
    f = io.StringIO()
    writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return f.getvalue().encode('ascii')


def subject(family, archive, person=None, trace='', alternate=False):
    row = dict.fromkeys(SUBJECT, '')
    seed = archive['seed']
    row.update(family=family, seed=seed, status='lost' if not archive['sample_active'] else 'ineligible')
    cap = archive['capture']
    if cap is None:
        return row
    a, b, _, packets = n.e.schedule(seed)
    row.update(status='entry_loss', uid=int(cap['agent']), slot=int(cap['slot']), width=int(cap['width']),
               first=a, second=a+b, horizon=len(packets), alternate=int(alternate), trace_sha256=trace)
    if person is not None:
        row.update(status='exposed', **{k: person[k] for k in
                   ('age', 'energy', 'health', 'lifespan', 'uptake', 'movement', 'removed')})
    row['energy_band'] = summary.band(row['energy'])
    return row


def reduce_uid(work, family, archive, alternate):
    trace, sections = n.read(work/'main', archive)
    if alternate:
        other, _ = n.read(work/'alt', archive)
        check(other == trace, 'alternate digest')
    branches = []
    for person, row, steps in measure.probe(archive, sections):
        row.update({'scent_'+k: v for k, v in scent.diagnose(person, row, steps).items()})
        branches.append(row)
    check(len(branches) == 60, 'assay coverage')
    entry = subject(family, archive, person, trace, alternate)
    for row in branches:
        summary.audit(row, entry)
    weights = None
    if person is not None:
        policy = person['policy']
        weights = dict(seed=archive['seed'], uid=entry['uid'], gather=policy[88],
                       rest=policy[8], difference=policy[88]-policy[8])
    return entry, branches, weights


def render(work, rows, anchors, full):
    outputs = {mode+'.sources': (work/mode/'sources').read_bytes() for mode in ('main', 'alt')}
    entrants, branches, slopes = [], [], []
    for family, archives in rows.items():
        for archive in archives:
            if archive['capture'] is None:
                entrants.append(subject(family, archive))
                continue
            entry, copies, weight = reduce_uid(work, family, archive,
                                                          full or archive['seed'] in anchors)
            entrants.append(entry)
            branches.extend(copies)
            if weight:
                slopes.append(weight)
        print(family, 'scalar, ledger, control and stock audits passed', flush=True)
    outputs.update({'origins.csv': table(entrants), 'branches.csv': table(branches),
                    'scent.csv': table(scent.summarize(branches)), 'weights.csv': table(slopes)})
    return outputs


def decode(raw):
    labels = {'stock', 'family', 'status', 'trace_sha256', 'energy_band', 'arm', 'comparison'}
    return [{k: int(v) if k not in labels and v != '' else v for k, v in row.items()}
            for row in csv.DictReader(io.StringIO(raw.decode('ascii')))]


def verify(inputs, archives, anchors, full):
    entrants = decode(inputs['origins.csv'])
    observations = decode(inputs['branches.csv'])
    planned = [(family, r) for family, rows in archives.items() for r in rows]
    for entry, (family, archive) in zip(entrants, planned, strict=True):
        seed = archive['seed']
        if not archive['capture']:
            check(entry == subject(family, archive), 'loss accounting')
            continue
        present = entry if entry['status'] == 'exposed' else None
        h = entry['trace_sha256']
        check(len(h) == 64 and len(bytes.fromhex(h)) == 32, 'trace digest')
        check(entry == subject(family, archive, present, h, full or seed in anchors), 'origin identity')
        if present:
            check(entry['age'] == int(archive['capture']['age'])+4 and
                  entry['removed'] == archive['end_active']-1 and entry['energy'] > 0 and
                  entry['health'] > 0 and 4 <= entry['uptake'] <= 7, 'entry state')
    all_rows, paired = summary.summarize(entrants, observations)
    check(table(scent.summarize(observations)) == inputs['scent.csv'], 'scent aggregate drift')
    for r in observations:
        check(sum(r['scent_'+k] for k in scent.OUTCOMES) == r['ticks'] and
              r['scent_flip1']+r['scent_flip2'] <= r['scent_rest_gather']+r['scent_gather_rest'],
              'individual scent identity')
    for row in decode(inputs['scent.csv']):
        check(row['choices'] == sum(row[k] for k in scent.OUTCOMES)
              and row['flips'] == row['rest_gather']+row['gather_rest'], 'scent identity')
    for s, r in zip(decode(inputs['scent.csv']), [r for r in all_rows if r['scope'] == 'all'], strict=True):
        check((s['stock'], s['arm'], s['choices']) == (r['stock'], r['arm'], r['ticks']),
              'scent denominators')
    weights = decode(inputs['weights.csv'])
    for r, entry in zip(weights, [x for x in entrants if x['status'] == 'exposed'], strict=True):
        check((r['seed'], r['uid']) == (entry['seed'], entry['uid']) and
              r['difference'] == r['gather']-r['rest'], 'scent weight')
    check(inputs['main.sources'] != inputs['alt.sources'], 'alternate source drift')
    outputs = dict(inputs, **{'summary.csv': table(all_rows), 'paired.csv': table(paired)})
    sources = {name: digest((n.HERE/name).read_bytes()) for name in
               ('native.py', 'measure.py', 'scent.py', 'summary.py', 'run.py')}
    report = dict(census=n.PIN, origins=Counter(r['status'] for r in entrants),
                  main=128, alternate=128 if full else len(anchors), branches=len(observations),
                  native_decisions=sum(r['ticks'] for r in observations),
                  calibration_decisions=50*len(weights),
                  plan_sha256=digest((n.HERE/'PLAN.md').read_bytes()), readers=sources,
                  scalar_dependencies={p.name: digest(p.read_bytes()) for p in
                    [n.e.HERE/k for k in ('run.py', 'readout.py', 'supply.py')]},
                  exploratory_scent_weight_counts=Counter(r['difference'] for r in weights),
                  sha256={k: digest(v) for k, v in outputs.items()})
    outputs['results.json'] = (json.dumps(report, sort_keys=True, indent=2)+'\n').encode()
    return report, outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, help='use the private traces from living.native')
    parser.add_argument('--anchors', action='store_true', help='require the 33 fixed alternates only')
    parser.add_argument('--record', action='store_true')
    args = parser.parse_args()
    archives, _, anchors = n.assignments()
    if args.work:
        inputs = render(args.work, archives, anchors, not args.anchors)
    else:
        check(not args.record, 'record needs native traces')
        names = ('main.sources', 'alt.sources', 'origins.csv', 'branches.csv', 'scent.csv', 'weights.csv')
        inputs = {k: (DATA/k).read_bytes() for k in names}
    report, outputs = verify(inputs, archives, anchors, not args.anchors)
    if args.record:
        DATA.mkdir(exist_ok=True)
        for k, v in outputs.items():
            n.census.save(DATA/k, v)
    for k, v in outputs.items():
        check(v == (DATA/k).read_bytes(), 'result drift '+k)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
