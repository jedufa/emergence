"""Audit each selected slot against its full original exposed census."""
import argparse
from collections import Counter
from hashlib import sha256
import json

from . import generate as g
from ..fork import report as prior

check = g.check


def baseline(pool, cells):
    raw = g.reference(pool)
    last = g.r.a.archive.branch(raw.splitlines()[-1].decode('ascii'),g.TICK,
                                signed_switches=True,gain=9)
    check(last['id']==pool and last['noise']==1 and last['tick']==g.TICK, 'exposed endpoint')
    check([(x['pool'],x['slot']) for x in cells]==[(pool,i) for i in range(256)], 'slot order')
    for cell in cells:
        g.r.a.archive.machine(cell['code'],True)
        check(cell['state'] in range(8) and cell['gap'] in range(6) and
              cell['sign'] in (-1,1) and cell['rule'] in (0,1) and cell['first']==0 and
              -9 <= cell['energy'] < 128 and cell['tagged'] in (0,1), 'slot fields')
    living = [x for x in cells if x['energy']>0]
    check(Counter(x['code'] for x in living)==last['hist'] and
          sum(x['energy'] for x in living)==last['finish'] and
          living[last['rank']]['code']==last['draw'], 'historical census')
    code,site,strong = g.selection(pool)
    matches = [x for x in living if x['code']==code]
    check(matches and [x for x in cells if x['tagged']]==matches[:1], 'first living match')
    return dict(ledger_sha256=sha256(raw).hexdigest(), live=len(living), copies=len(matches),
                resident=matches[0], site=site, strong=strong, bits=strong.bit_count(),
                natural='reset' if code[site]=='0' else 'retain')


def paired(pool, rows, count=g.COUNT):
    first = g.START+g.POOLS.index(pool)*g.COUNT
    check(len(rows)==2*count, 'pair count')
    pairs = []
    for j in range(count):
        pair = rows[2*j:2*j+2]
        for arm,x in enumerate(pair):
            check((x['pool'],x['id'],x['reset'])==(pool,first+j,arm),'pool, seed or arm')
            # The newborn study has the same span and counters. Express the
            # absolute peak tick relative to its own start for this check.
            check(g.SPAN==prior.SPAN, 'duration')
            prior.validate(dict(x,reverted=arm,peak_tick=x['peak_tick']-g.TICK+prior.g.TICK))
        pairs.append(tuple(pair))
    return pairs


def summarize(pairs):
    # The first member always retains, whichever table was natural.
    result = prior.summarize(pairs)
    arms = result['arms']
    result['arms'] = dict(retain=arms['actual_bit'],reset=arms['reverted'])
    test = result['presence']
    test['passes'] = test['net']>0 and test['p']<.025
    return result


def report(write=False):
    data = {k:(g.HERE/(k+'.csv')).read_bytes() for k in ('population','futures')}
    slots = list(prior.decode(data['population'].decode('ascii'),g.SLOTS))
    runs = list(prior.decode(data['futures'].decode('ascii'),g.FIELDS))
    check(len(slots)==512 and len(runs)==4*g.COUNT, 'file sizes')
    records = {}
    for j,pool in enumerate(g.POOLS):
        start = baseline(pool,slots[256*j:256*(j+1)])
        pairs = paired(pool,runs[2*g.COUNT*j:2*g.COUNT*(j+1)])
        records[str(pool)] = dict(baseline=start,**summarize(pairs))
    result = dict(pools=records,both_pass=all(v['presence']['passes'] for v in records.values()),
                  sha256={k:sha256(raw).hexdigest() for k,raw in data.items()})
    g.r.save(g.HERE/'results.json',result,write)
    return result


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--write',action='store_true')
    print(json.dumps(report(cli.parse_args().write),indent=2))
