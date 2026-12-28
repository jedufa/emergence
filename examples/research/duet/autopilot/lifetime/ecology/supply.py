"""Paired post-update stock sensitivity for the frozen living pilot."""
import argparse
import csv
from io import StringIO
import json
from pathlib import Path
import tempfile

from examples.research.duet.autopilot.lifetime.ecology import run as e

LEVELS = (8, 16, 32, 64)
VERSION = 'duet.ecology.stock.v1'


def patch(level):
    e.check(level in LEVELS, 'unknown stock')

    def customize(cu, header, directory, alternate):
        e.customize(cu, header, directory, alternate)
        src = directory.parent.parent / 'autopilot/lifetime/ecology/probe.cpp'
        replace = e.opening.replace
        text = replace(src, src.read_text(), 'constexpr int entry_tick=57600;',
                       '#include "stock.hpp"\nconstexpr int entry_tick=57600;')
        text = replace(src, text, 'field<std::uint16_t>(w.row,kResourceOffset)[site]=512;',
                       f'field<std::uint16_t>(w.row,kResourceOffset)[site]=supply(w,site,{level});')
        src.write_text(replace(src, text, 'live_score.stock>=7', f'live_score.stock=={level}'))

    return customize


def repeat(level, archived):
    reference, sources = None, {}
    for mode in ('main', 'alt'):
        with tempfile.TemporaryDirectory() as work:
            exe = e.opening.build(Path(work), mode, e.HERE/'probe.cpp', customize=patch(level))
            sources[mode] = e.source_hash(exe)
            records = []
            for archive in archived:
                r = e.exercise(exe, archive)
                e.audit(r, archive)
                records.append(r)
                print(level, mode, r['seed'], 'verified', flush=True)
            if reference is None:
                reference = records
            e.check(reference == records, 'stock build disagreement')
    return reference, sources


def first_split(left, right):
    """Audit the common physical history up to the first changed choice."""
    result = dict(split_tick='', reference_action='', stock_action='', reference_stock='',
                  reference_margin='', stock_margin='')
    for t, (x, y) in enumerate(zip(left, right)):
        for field in ('uid', 'age', 'tick', 'site', 'before', 'health', 'hidden', 'cue', 'good', 'fee'):
            e.check(x[field] == y[field], 'pre-split drift in ' + field)
        e.check(all(x['features'][k] == y['features'][k] for k in range(16) if k not in (3, 15)),
                'non-stock observation drift')
        if x['action'] != y['action']:
            result.update(split_tick=t, reference_action=x['action'], stock_action=y['action'],
                          reference_stock=x['stock'], reference_margin=x['scores'][5]-x['scores'][0],
                          stock_margin=y['scores'][5]-y['scores'][0])
            return result
        for field in ('destination', 'intake', 'after', 'remaining', 'alive', 'updated'):
            e.check(x[field] == y[field], 'unequal result before action split')
    e.check(len(left) == len(right), 'exposure changed without an action split')
    return result


def compare(level, archived, original, records):
    rows = []
    for archive, base, trial in zip(archived, original, records, strict=True):
        e.check(base['person'] == trial['person'], 'entry state changed')
        before, after = e.audit(base, archive), e.audit(trial, archive)
        for raw in trial['steps'] + trial['fixtures']:
            e.check(raw[e.FIELDS.index('stock')] == level, 'incorrect stock')
        for (polarity, arm), trace in after.items():
            row = e.measure(trial['seed'], trial['uid'], polarity, arm, trace)
            row.update(stock=level, **first_split(before[polarity, arm], trace))
            rows.append(row)
    return rows


def verify(folder, replay=False, record=False):
    base = e.verify(e.HERE/'data')
    original = [json.loads(s) for s in (e.HERE/'data/receipts.jsonl').read_bytes().splitlines()]
    archived = e.assignments()
    saved = {} if replay or record else json.loads((folder/'summary.json').read_bytes())['builds']
    outputs, rows, builds, counts = {}, [], {}, {}
    for level in LEVELS:
        name = f'stock{level}.jsonl'
        if replay or record:
            receipts, sources = repeat(level, archived)
        else:
            receipts = [json.loads(s) for s in (folder/name).read_bytes().splitlines()]
            sources = saved[str(level)]
        builds[str(level)] = sources
        outputs[name] = b''.join(map(e.emit, receipts))
        matched = compare(level, archived, original, receipts)
        rows.extend(matched)
        switched = [row for row in matched if row['arm'] == 'switch']
        counts[str(level)] = dict(switch=e.totals(switched),
                                  switch_splits=sum(row['split_tick'] != '' for row in switched),
                                  all_steps=sum(row['ticks'] for row in matched),
                                  all_splits=sum(row['split_tick'] != '' for row in matched))
    identities = [v[mode] for v in builds.values() for mode in ('main', 'alt')]
    e.check(len(set(identities)) == 8 and all(len(x) == 64 for x in identities), 'stock sources')
    stream = StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    outputs['branches.csv'] = stream.getvalue().encode()
    report = dict(protocol=VERSION, reference_sha256=base['receipts_sha256'],
                  driver_sha256=e.digest(Path(__file__).read_bytes()),
                  plan_sha256=e.digest((e.HERE/'SUPPLY_PLAN.md').read_bytes()),
                  builds=builds, branches=len(rows), stocks=counts,
                  sha256={k:e.digest(body) for k, body in outputs.items()})
    outputs['summary.json'] = (json.dumps(report, indent=2, sort_keys=True)+'\n').encode()
    if record:
        folder.mkdir(exist_ok=True, parents=True)
        for name, body in outputs.items():
            e.late.save(folder/name, body)
    for name, body in outputs.items():
        e.check((folder/name).read_bytes() == body, 'stock receipt drift ' + name)
    return report


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--folder', type=Path, default=e.HERE/'stock')
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument('--replay', action='store_true')
    mode.add_argument('--record', action='store_true')
    args = cli.parse_args()
    result = verify(args.folder, args.replay, args.record)
    print(VERSION, result['branches'], 'paired trajectories,',
          sum(v['all_steps'] for v in result['stocks'].values()), 'native decisions')
