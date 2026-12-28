"""Recompute the finite scan and compare both native build receipts on request."""
import argparse
import csv
from io import StringIO
import json
from pathlib import Path
import tempfile

from . import native, replay, scan, common

HERE, e, check = native.HERE, native.e, native.check


def line(row):
    return (json.dumps(row, sort_keys=True, separators=(',', ':'))+'\n').encode()


def search(entries, tape):
    main, repeated, witnesses = [], [], []
    output = StringIO()
    columns = ('seed', 'uid', 'length', 'orders', 'no_common_gather', 'death', 'acquired',
               'private_difference', 'prior_robust', 'shared_feeder')
    table = csv.DictWriter(output, fieldnames=columns, lineterminator='\n')
    table.writeheader()
    for item, cap in entries:
        base = scan.one(item, cap, tape)
        fixed = scan.one(item, cap, tape, repeated=True)
        for a, b in zip(base['groups'], fixed['groups'], strict=True):
            for key, count in b['totals'].items():
                if key.startswith('robust/'):
                    check(count <= a['totals'].get(key, 0), 'repeated result outside parent')
                elif key not in ('prior_robust', 'shared_feeder'):
                    check(count == a['totals'][key], 'different induction denominator')
            table.writerow(dict(seed=base['seed'], uid=base['uid'], length=a['length'],
                                **{k: b['totals'].get(k, 0) for k in columns[3:]}))
            if a['first']:
                witnesses.append(dict(seed=base['seed'], uid=base['uid'], scan=a, repeated=b))
        main.append(base)
        repeated.append(fixed)
    outcomes = dict(scan=scan.summary(main), repeated=scan.summary(repeated, repeated=True))
    tasks = []
    for name, results in [('scan', main), ('repeated', repeated)]:
        for i, record in enumerate(results):
            tasks.extend((name, i, route) for route in replay.groups(record))
    index, = [i for i, r in enumerate(repeated) if r['uid'] == common.UID]
    result = common.calculate(*entries[index], tape, repeated[index])
    tasks.extend(('common', index, route) for route in common.routes(result))
    outcomes['common'] = result
    return outcomes, output.getvalue().encode(), b''.join(map(line, witnesses)), tasks


def capture(entries, tape, tasks, result, exe=None):
    records, totals = [], {}
    for name, i, route in tasks:
        item, cap = entries[i]
        rows = replay.reconstruct(item, cap, route, tape)
        if exe:
            observed = replay.observe(exe, item, cap, route)
            check(observed == rows, 'native transcript differs from reconstruction')
            rows = observed
        if name == 'common':
            data = common.audit(rows, item, cap, route, tape, result)
        else:
            data = replay.audit(rows, item, cap, route, tape)
        stats = totals.setdefault(name, dict(routes=0, decisions=0, train_margin=10**9,
                                              query_margin=10**9))
        stats['routes'] += 1
        stats['decisions'] += len(rows)
        for key in ('train_margin', 'query_margin'):
            stats[key] = min(stats[key], data[key])
        records.append(dict(name=name, seed=item['seed'], uid=item['person']['uid'],
                            food=route['food'], **data))
    return totals, b''.join(map(line, records))


def verify(folder=HERE, *, record=False, full=False):
    entries = list(native.t.o.entries())
    saved = None
    stamps = {}
    if full or record:
        for mode in native.t.f.census.BUILDS:
            with tempfile.TemporaryDirectory() as work:
                exe, stamps[mode] = native.build(Path(work), mode)
                samples = native.calibration(exe)
                if saved is None:
                    saved = samples
                    tape = native.tape(samples)
                    report, origins, cases, tasks = search(entries, tape)
                    totals, receipts = capture(entries, tape, tasks, report['common'])
                check(samples == saved, 'calibration differs across builds')
                check((totals, receipts) == capture(entries, tape, tasks, report['common'], exe),
                      'native replay differs across builds')
    else:
        calibration = json.loads((folder/'calibration.json').read_bytes())
        saved, stamps = calibration['samples'], calibration['sources']
        tape = native.tape(saved)
        report, origins, cases, tasks = search(entries, tape)
        totals, receipts = capture(entries, tape, tasks, report['common'])
    check(set(stamps) == set(native.t.f.census.BUILDS) and len(set(stamps.values())) == 2,
          'native source coverage')
    files = {'origins.csv': origins, 'cases.jsonl': cases, 'receipts.jsonl': receipts,
             'calibration.json': line(dict(samples=saved, sources=stamps))}
    report.update(protocol='duet.threshold.feasibility.v1', native=totals,
                  capacities=[d['stock'] for d in tape],
                  sha256={k: e.digest(v) for k, v in files.items()})
    files['results.json'] = (json.dumps(report, sort_keys=True, indent=2)+'\n').encode()
    for name, data in files.items():
        path = folder/name
        if record:
            e.late.save(path, data)
        check(path.read_bytes() == data, 'result mismatch in '+name)
    return report


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--folder', type=Path, default=HERE)
    group = cli.add_mutually_exclusive_group()
    group.add_argument('--record', action='store_true')
    group.add_argument('--replay', dest='full', action='store_true')
    data = verify(**vars(cli.parse_args()))
    print(data['protocol'], data['native'], data['common']['design'])
