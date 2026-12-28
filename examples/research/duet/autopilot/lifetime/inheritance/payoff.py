"""Replay one physical tick for the last surviving alternative of each unmatched history."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from io import StringIO
import json
from pathlib import Path
import tempfile

from . import native, run as r, last

HERE, n, check = native.HERE, native.n, native.check
FIELDS = ('uid choice rival alternative tick action energy fee harvest ready alive '
          'final_energy health world_births').split()


def patch(cu, header, directory, alternate):
    native.patch(cu, header, directory, alternate)
    src = directory.parent.parent/'autopilot/lifetime/ancestry/depth.cpp'
    edit = n.opening.replace
    code = src.read_text()
    for before, after in (
        ('    Levels member', '    #include "../inheritance/payoff.hpp"\n    Levels member'),
        ('        prepare(base);', '        prepare(base); read_cases(base);'),
        ('    w.finish(z,base);', '    w.finish(z,base);\n'
         '    w.pay.close(); assert(w.pay && w.explained==11 && !w.control);')
    ):
        code = edit(src, code, before, after)
    src.write_text(code)
    field = directory.parent/'growth/field.hpp'
    anchor = '        advance_reference_kernel(w.row,kStateBytes,w.scratch,sizeof(w.scratch),'
    code = edit(field, field.read_text(), anchor, '''
        if constexpr (requires { observer.forks(z,score,poison,env.minimum); })
            observer.forks(z,score,poison,env.minimum);
''' + anchor)
    anchor = '        levels::split_fee(z,actions);'
    field.write_text(edit(field, code, anchor, '''
        if constexpr (requires { observer.confirm(z); }) observer.confirm(z);
''' + anchor))


def replay(mode):
    data = json.loads(native.SOURCE.read_bytes())
    ref = json.loads(n.d5.RESULT.read_bytes())
    row = next(r for r in n.d5.assignments() if int(r['seed']) == native.SEED)
    prior = next(r for r in ref['rows'] if r['seed'] == native.SEED)
    cases = last.inspect()
    lines = []
    for case in cases:
        winner = case['rivals'][0]
        check(all(x['action'] == winner['action'] for x in case['rivals']), 'ambiguous rival')
        fields = [case['uid'], case['choice'], winner['uid'], *case['scores'], *winner['scores']]
        lines.append(' '.join(map(str, fields))+'\n')
    with tempfile.TemporaryDirectory() as work:
        tmp = Path(work)
        base = tmp/'archive'
        base.with_suffix('.wanted').write_text(''.join(f'{uid}\n' for uid in sorted(data['last'])))
        base.with_suffix('.alternatives').write_text(''.join(lines))
        exe = n.opening.build(tmp, mode, n.a.HERE/'depth.cpp', customize=patch)
        raw, _ = n.capture(exe, base, row, prior)
        check(r.e.digest(raw) == data['native_sha256'], 'transmission drift')
        expected = json.loads((r.DATA/'summary.json').read_bytes())
        check(r.e.digest(base.with_suffix('.choices').read_bytes()) == expected['choices'] and
              base.with_suffix('.matches').read_bytes() == (r.DATA/'matches.txt').read_bytes(),
              'world history changed')
        return n.a.source(exe), [dict(zip(FIELDS, map(int, line.split()), strict=True))
                                for line in base.with_suffix('.payoffs').read_text().splitlines()]


def audit(rows):
    cases = {c['uid']: c for c in last.inspect()}
    check(len(rows) == 22 and len(cases) == 11, 'payoff coverage')
    counts = dict(gains=0, ties=0, losses=0, energy_difference=0)
    for x, y in zip(rows[::2], rows[1::2], strict=True):
        case = cases.pop(x['uid'])
        check(all(x[k] == y[k] for k in ('uid', 'choice', 'rival', 'tick', 'energy', 'fee')), 'fork')
        check((x['alternative'], y['alternative']) == (0, 1) and x['choice'] == case['choice']
              and x['tick'] == 72000-case['age']+x['choice']-1 and x['rival'] == case['rivals'][0]['uid']
              and x['action'] == case['actual'] and y['action'] == case['rivals'][0]['action'], 'alignment')
        for d in (x, y):
            move = d['energy']-d['fee']-(d['action'] != 0)+d['harvest']-d['ready']
            check((move > 0 if 1 <= d['action'] <= 4 else move == 0) and
                  (d['action'] == 5 or d['harvest'] == 0), 'harvest accounting')
            if d['alive']:
                check(d['health'] > 0 and d['ready']-d['final_energy'] in (0, 15), 'parent debit')
            else:
                check(d['health'] == d['final_energy'] == -32768, 'slot replacement')
        diff = x['ready']-y['ready']
        counts['gains' if diff > 0 else 'losses' if diff < 0 else 'ties'] += 1
        counts['energy_difference'] += diff
    return counts


def verify(record=False, full=False):
    if full or record:
        with ThreadPoolExecutor(max_workers=2) as pool:
            (m, rows), (a, alt) = pool.map(replay, n.d5.MODES)
        check(m != a and rows == alt, 'payoff builds')
        hashes = dict(main=m, alt=a)
    else:
        rows = [dict(zip(FIELDS, map(int, row.values()), strict=True))
                for row in csv.DictReader(StringIO((r.DATA/'payoffs.csv').read_text()))]
        hashes = json.loads((r.DATA/'payoffs.json').read_bytes())['builds']
    totals = audit(rows)
    body = r.table(rows)
    report = dict(protocol='duet.frozen.payoff.v1', builds=hashes, totals=totals, digest=r.e.digest(body))
    for name, blob in (('payoffs.csv', body), ('payoffs.json', r.e.emit(report))):
        if record:
            n.a.save(r.DATA/name, blob)
        check((r.DATA/name).read_bytes() == blob, name+' drift')
    return totals


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument('--record', action='store_true')
    mode.add_argument('--replay', action='store_true')
    args = cli.parse_args()
    print(verify(args.record, args.replay))
