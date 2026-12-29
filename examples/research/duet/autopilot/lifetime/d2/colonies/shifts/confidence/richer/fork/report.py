"""Check the newborn, historical continuation and prospective paired outcomes."""
import argparse
import csv
from hashlib import sha256
import io
import json

from . import generate as g

check = g.check
SPAN = g.HORIZON-g.TICK


def decode(text, fields):
    source = csv.DictReader(io.StringIO(text))
    check(source.fieldnames == fields, 'column labels')
    for row in source:
        check(None not in row and None not in row.values(), 'row length')
        yield {k:v if k == 'code' else int(v) for k,v in row.items()}


def validate(x):
    check(x['reverted'] in (0,1) and all(v >= 0 for v in x.values()), 'treatment or counts')
    n, t, peak = x['terminal'], x['ticks'], x['peak']
    check(1 <= t <= SPAN and (not n or t == SPAN), 'premature stop')
    check(n == 1+x['births']-x['deaths']-x['displaced'], 'ancestry balance')
    check(n <= peak and 1 <= peak <= min(256,1+x['births']), 'peak')
    check(g.TICK <= x['peak_tick'] <= g.TICK+t and
          (peak == 1) == (x['peak_tick'] == g.TICK), 'peak tick')
    check(t <= x['steps'] <= 1+(t-1)*peak, 'tagged steps')
    check(x['edited'] <= x['births'] <= x['steps'] and x['deaths'] <= x['steps'], 'events')


def paired(text, count=g.COUNT):
    data = list(decode(text,g.FIELDS))
    check(len(data) == 2*count, 'pair count')
    pairs = []
    for j in range(count):
        a,b = data[2*j:2*j+2]
        check(a['id'] == b['id'] == g.START+j and
              (a['reverted'], b['reverted']) == (0,1), 'seed or arm order')
        validate(a)
        validate(b)
        pairs.append((a,b))
    return pairs


def baseline(slots, original):
    record = json.loads((g.g.HERE/f'ancestry-{g.POOL}.json').read_text())['ancestry']
    raw = g.ancestry._rows(g.g.HERE/'ledger',g.POOL)
    check(sha256(raw).hexdigest() == record['ledger_sha256'], 'source ledger hash')
    path = record['ancestry_id_born_end']
    j = next(j for j,x in enumerate(path) if x[0]==g.BIRTH)
    check(j > 0 and path[j-1][0]==g.PARENT and path[j][1]==g.TICK, 'birth')
    versions = record['versions']
    v = next(i for i,row in enumerate(versions) if row['id']==g.BIRTH)
    child, parent = versions[v]['code'], versions[v-1]['code']
    check(g.ancestry.flip(child,64) == parent and versions[v]['edit']['bit']==64, 'mutation')
    cells = list(decode(slots,g.SLOTS))
    check([x['slot'] for x in cells]==list(range(256)) and
          len({x['person'] for x in cells})==256, 'pool coverage')
    for x in cells:
        g.r.a.archive.machine(x['code'], True)
        check(x['sign'] in (-1,1) and x['state'] in range(8) and x['rule'] in (0,1) and
              -9 <= x['energy'] < 128 and x['gap'] in range(6) and x['first']==0, 'state')
        check(x['tagged']==int(x['person']==g.BIRTH), 'tag')
    pick, = [x for x in cells if x['tagged']]
    source, = [x for x in cells if x['person']==g.PARENT]
    check(pick['code']==child and source['code']==parent and source['energy']>0, 'parent')
    check(pick['state']==pick['gap']==0 and pick['energy']==64, 'newborn')
    hist, = list(decode(original, g.FIELDS))
    validate(hist)
    c = record['counts']['occupancy']['negative_clade']
    check(hist['id']==g.POOL and hist['reverted']==0 and hist['ticks']==SPAN, 'reference arm')
    for x,y in [('terminal','endpoint'),('peak','peak'),('peak_tick','peak_tick'),('steps','cell_ticks')]:
        check(hist[x]==c[y], 'historical clade '+x)
    check(c['first']==g.TICK, 'emergence')
    return dict(pool=g.POOL, tick=g.TICK, event=g.BIRTH, slot=pick['slot'], code=child,
                source=g.PARENT, source_slot=source['slot'], source_code=parent, edit=versions[v]['edit'],
                ledger_sha256=record['ledger_sha256'], alive=sum(x['energy']>0 for x in cells), original=hist)


def summarize(pairs):
    n = len(pairs)
    check(n > 0, 'empty pairs')
    out = {}
    for branch,name in enumerate(('actual_bit','reverted')):
        rows = [p[branch] for p in pairs]
        alive = sum(x['terminal']>0 for x in rows)
        out[name] = dict(present=alive, fraction=alive/n,
                         mean_terminal=sum(x['terminal'] for x in rows)/n,
                         mean_peak=sum(x['peak'] for x in rows)/n,
                         mutations=sum(x['edited'] for x in rows))
    diffs = [(x['terminal']>0)-(y['terminal']>0) for x,y in pairs]
    test = g.r.compare(diffs)
    both = sum(x['terminal']>0 and y['terminal']>0 for x,y in pairs)
    test.update(both=both, neither=test['ties']-both, difference=test['net']/n,
                passes=test['net']>0 and test['p']<.05)
    descriptive = {}
    for key in ('terminal','peak'):
        d = [x[key]-y[key] for x,y in pairs]
        descriptive[key] = dict(higher=sum(v>0 for v in d), lower=sum(v<0 for v in d),
                                tied=d.count(0), mean_difference=sum(d)/n)
    return dict(pairs=n, arms=out, presence=test, descriptive=descriptive)


def report(write=False):
    data = {k:(g.HERE/(k+'.csv')).read_bytes() for k in ('population','original','futures')}
    base = baseline(data['population'].decode('ascii'),data['original'].decode('ascii'))
    results = summarize(paired(data['futures'].decode('ascii')))
    results.update(baseline=base, sha256={k:sha256(raw).hexdigest() for k,raw in data.items()})
    g.r.save(g.HERE/'results.json',results,write)
    return results


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--write',action='store_true')
    print(json.dumps(report(cli.parse_args().write),indent=2))
