"""Matched-energy good/bad and bad/good orders in an isolated score replay."""
import argparse
from collections import Counter
import json
from pathlib import Path
import tempfile

from . import orientation as o
from .entry import HERE, check, e, native, source

ORDERS = ('good_bad', 'bad_good')


def choices(item, stock, t, balance, private):
    """Reuse the actual sensor vector apart from the expressly updated fields."""
    p = item['person']
    readings = item['first'][stock]['features'].copy()
    readings[1] = e.clip(balance//8-16)
    readings[8] = 0
    readings[10] = e.clip((p['age']+t)//8-16)
    readings[14] = 32*((e.ENTRY+t) % 2)-16
    base = source.dot(p['policy'], readings, private)
    slopes = p['policy'][8::16]
    return [native.winner([a+cue*b for a, b in zip(base, slopes, strict=True)])
            for cue in o.s.LEVELS]


def common(item, t, conditions):
    for stock in o.STOCKS:
        tables = [choices(item, stock, t, balance, private) for balance, private in conditions]
        for j, actions in enumerate(zip(*tables, strict=True)):
            if all(a == 5 for a in actions):
                return stock, o.s.LEVELS[j]
    return None


def one(item, cap):
    p = item['person']
    check(all(d['fee'] == item['first']['32']['fee'] for d in item['first'].values()),
          'first upkeep differs')
    debit = item['first']['32']['fee']
    start, amount = p['energy'], p['uptake']
    model = native.Model(cap)
    model.base = [0]*7
    model.lookup.clear()
    h = tuple(p['hidden'])
    initial = model.score(h)
    check(list(initial) == source.memory({'capture': cap}, p), 'historical private offset drift')
    first = common(item, 0, [(start, initial)])
    interim = [start-debit-1+u for u in (amount, -amount)]

    logs, rows = [], []
    for fee in (0, 1):
        row = dict(seed=item['seed'], uid=p['uid'], fee=fee, first=first, second=None,
                   start=start, interim=interim, terminal=start-2-debit-fee, middle=[], hits=[])
        rows.append(row)
        final = row['terminal']
        row['solvent'] = min(*interim, final) > 0
        if not row['solvent']:
            continue
        after_first, after_second = [], []
        for mid in interim+[interim[0]]:
            actor = native.Actor(model, False, logs, h)
            actor.receive(mid)
            after_first.append((mid, actor.scores()))
            actor.receive(final)
            after_second.append(actor.scores())
        check(logs[-1] == logs[-3], 'same-order sham mismatch')
        second = row['second'] = common(item, 1, after_first[:2])
        for stock in o.STOCKS:
            tables = {name: choices(item, stock, 2, final, private)
                      for name, private in zip(ORDERS, after_second[:2], strict=True)}
            silenced = [choices(item, stock, 2, final, (0,)*7) for _ in ORDERS]
            check(silenced[0] == silenced[1], 'different silenced action')
            mids = [cue for cue, a, b in zip(o.s.LEVELS, *tables.values(), strict=True)
                    if {a, b} == {0, 5}]
            if mids:
                row['middle'].append(dict(stock=stock, first=mids[0], last=mids[-1], count=len(mids)))
            m = p['policy'][88]-p['policy'][8]
            hit = o.shifted(tables, ORDERS, m)
            if hit:
                check(hit['levels'][1] in mids, 'missing common middle')
                row['hits'].append(dict(stock=stock, **hit))
    return rows, native.encode(model, logs) if logs else (b'', b'')


def report():
    totals = {str(fee): Counter() for fee in (0, 1)}
    records, raw, expected = [], [], []
    for item, cap in o.entries():
        rows, (input_data, truth) = one(item, cap)
        raw.append(input_data)
        expected.append(truth)
        for row in rows:
            can = bool(row['solvent'] and row['first'] and row['second'])
            totals[str(row['fee'])].update(exposed=1, solvent=int(row['solvent']),
                initial_gather=int(bool(row['first'])), supported=int(can),
                any_middle=int(bool(row['middle'])), any_threshold=int(bool(row['hits'])),
                supported_middle=int(can and bool(row['middle'])),
                supported_threshold=int(can and bool(row['hits'])))
            records.append(row)
    x, y = b''.join(raw), b''.join(expected)
    check(len(records) == 252, 'exposure count')
    result = dict(protocol='duet.threshold.order.v1', assigned=512, totals=totals,
                  input_sha256=e.digest(x), output_sha256=e.digest(y), updates=y.count(b'\n'),
                  record_sha256=e.digest(e.emit(records)),
                  cases=[r for r in records if r['middle']])
    return result, x, y


def verify(folder=HERE, *, record=False, replay=False):
    data, x, y = report()
    if replay or record:
        with tempfile.TemporaryDirectory() as work:
            native.verify(x, y, Path(work))
            for mode in native.BUILDS:
                name = 'actor-'+mode+'.sources'
                check((Path(work)/name).read_bytes() == (native.HERE/'data'/name).read_bytes(),
                      'native inputs drift')
    path = folder/'order.json'
    body = (json.dumps(data, sort_keys=True, indent=2)+'\n').encode()
    if record:
        e.late.save(path, body)
    check(body == path.read_bytes(), 'order replay drift')
    return data


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument('--record', action='store_true')
    mode.add_argument('--replay', action='store_true')
    result = verify(**vars(cli.parse_args()))
    print(result['totals'], result['updates'])
