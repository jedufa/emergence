"""Reconcile both single substitutions, their double edit and transport."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from . import generate as g
from .. import lineages as r

check=r.check
FIELDS=('present','terminal','births','deaths','displaced','steps','net','edited',
        'resident_gap','resident_gain','gap_site','gain_site')


def baseline(folder):
    raw=(folder/'population.csv').read_bytes()
    slots=list(r.prior.decode(raw.decode('ascii'),g.SLOTS))
    check(len(slots)==256 and all(x['slot']==i and x['pool']==g.POOL and
          x['tagged']==int(i==255) and 1<=x['energy']<=127 and 0<=x['state']<8 and
          -1<=x['pause']<=5 and 0<=x['gap']<=5 and x['gap']+x['pause']<=5 and
          x['sign'] in (-1,1) and x['rule'] in (0,1) for i,x in enumerate(slots)),'population')
    data,_=g.ref(g.g.HERE/'first',g.POOL)
    t=g.p.branch(data.decode('ascii').splitlines()[-1],1)
    check(Counter(x['code'] for x in slots)==t['hist'] and t['rank']==255 and
          t['draw']==slots[255]['code']==g.CODE and
          sum(x['energy'] for x in slots)==t['finish'],'draw')
    return dict(resident=slots[255],sha256=sha256(raw).hexdigest())


def block(folder,idx,*,start=g.START,fields=g.FIELDS):
    raw=(folder/f'futures-{idx}.csv').read_bytes()
    rows=list(r.prior.decode(raw.decode('ascii'),fields))
    if fields!=g.FIELDS:
        rows=[{a:x[b] for a,b in zip(g.FIELDS,fields,strict=True)} for x in rows]
    check(len(rows)==8*g.BLOCK,'coverage')
    for i,x in enumerate(rows):
        check((x['pool'],x['id'],x['gate'],x['variant'])==
              (g.POOL,start+idx*g.BLOCK+i//8,i//4%2,i%4),'assignment')
        v={k:x[k] for k in g.FIELDS if k!='net'}
        v.update(reverted=0,peak_tick=x['peak_tick']-g.f.f.TICK+r.prior.g.TICK)
        r.prior.validate(v)
        check(x['resident_gap']<=x['gap_site']<=x['steps'] and
              x['resident_gain']<=x['gain_site']<=x['steps'],'address visits')
        check(x['gains']+x['losses']+x['wait']==x['steps'] and
              9*x['gains']-10*x['losses']-x['wait']==x['net'],'income')
        x['present']=int(x['terminal']>0)
    return [rows[k:k+8] for k in range(0,len(rows),8)],sha256(raw).hexdigest()


def describe(records):
    out={}
    for gate,arm in enumerate(g.p.ARMS):
        worlds=[x[4*gate:4*gate+4] for x in records]
        totals=[{name:sum(v[i][name] for v in worlds) for name in FIELDS} for i in range(4)]
        pairs={}
        for i,k in enumerate(('placement','order','both'),1):
            delta={name:r.interval([z[0][name]-z[i][name] for z in worlds])
                   for name in ('present','terminal','births','net')}
            paired=g.p.l.census.paired(sum(z[0]['present']>z[i]['present'] for z in worlds),
                                       sum(z[0]['present']<z[i]['present'] for z in worlds),len(worlds))
            pairs[k]=dict(difference=delta,sign_test=paired)
        interaction=r.interval([a['present']-b['present']-c['present']+d['present']
                                for a,b,c,d in worlds])
        out[arm]=dict(totals=totals,original_minus_edit=pairs,interaction=interaction,
                      reached_by_resident=[sum(x[0][k]>0 for x in worlds)
                                           for k in ('resident_gap','resident_gain')])
    out['after_minus_between']={k:r.interval([
        (x[4]['present']-x[i+4]['present'])-(x[0]['present']-x[i]['present']) for x in records])
        for i,k in enumerate(('placement','order','both'),1)}
    return out


def report(folder=g.HERE/'ledger',write=False):
    first=baseline(folder)
    blocks=[block(folder,i) for i in range(4)]
    rows=[row for vectors,_ in blocks for row in vectors]
    n=len(rows)//2
    checks=[describe(rows[:n]),describe(rows[n:])]
    combined=describe(rows)
    gates={}
    for k in ('placement','order'):
        def outcome(s):
            return s['after']['original_minus_edit'][k]
        gates[k]=(all(outcome(x)['difference']['present']['mean']>0 for x in checks)
                  and outcome(combined)['sign_test']['p']<.025)
    results=dict(baseline=first,sha256=[x for _,x in blocks],halves=checks,combined=combined,
                 original_benefit=gates)
    g.g.family.r.save(folder/'results.json',results,write)
    return results


if __name__=='__main__':
    a=ArgumentParser(description=__doc__)
    a.add_argument('--write',action='store_true')
    x=report(write=a.parse_args().write)
    for name in g.p.ARMS:
        print(name,[v['present'] for v in x['combined'][name]['totals']])
    print(x['original_benefit'])
