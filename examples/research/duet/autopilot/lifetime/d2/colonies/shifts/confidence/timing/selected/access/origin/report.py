"""Audit the two matched newborn forks and retain every displaced family."""
import argparse
import csv
from hashlib import sha256
from . import generate as g
from ... import report as old
from ..competition.report import effect

check=g.check


def read(index):
    root=g.HERE/'ledger'
    birth=g.BIRTHS[index]
    child=g.CHILDREN[index]
    def natural(name):
        with (g.HERE.parent/'natural'/name).open() as f:
            return [x for x in csv.DictReader(f) if int(x['birth'])==birth]
    fate,=natural('fates.csv')
    event,=natural('transitions.csv')
    check(int(event['tick'])==int(fate['start'])==g.TICKS[index] and event['bit']=='109'
          and event['child_code']==child and event['parent_code']==child[:36]+'0'+child[37:]
          and event['to']=='neighbor' and fate['status']=='displaced','birth receipt')
    raw=(root/f'{birth}-population.csv').read_bytes()
    slots=list(old.r.prior.decode(raw.decode('ascii'),g.base.SLOTS))
    check(len(slots)==256 and all(x['slot']==j and x['pool']==g.base.POOL and
          0<=x['state']<8 and x['sign'] in (-1,1) and x['rule'] in (0,1)
          and x['tagged'] in (0,1) for j,x in enumerate(slots)),'population')
    focal,=[x for x in slots if x['tagged']]
    check(focal['slot']==int(fate['slot']) and focal['sign']==int(fate['initial_sign']) and
          focal['rule']==int(fate['rule']) and focal['energy']==64 and focal['state']==0 and
          focal['pause']==-1 and focal['gap']==0 and focal['code']==child,'newborn')
    data=(root/f'{birth}-futures.csv').read_bytes()
    rows=list(old.r.prior.decode(data.decode('ascii'),g.FIELDS))
    check(len(rows)==2*g.COUNT,'coverage')
    for j,x in enumerate(rows):
        check((x['pool'],x['gate'],x['id'],x['variant'])==
              (g.base.POOL,1,g.STARTS[index]+j//2,j%2),'assignment')
        v={k:w for k,w in x.items() if k!='net'}
        v.update(reverted=x['variant'],peak_tick=x['peak_tick']-g.TICKS[index]+old.r.prior.g.TICK)
        old.r.prior.validate(v)
        check(x['resident_site']<=x['site']<=x['steps'],'visits')
        check(x['gains']+x['losses']+x['wait']==x['steps'] and
              9*x['gains']-10*x['losses']-x['wait']==x['net'],'income')
        x['present']=int(x['terminal']>0)
    pairs=list(zip(rows[::2],rows[1::2],strict=True))
    for a,b in pairs:
        check(bool(a['site'])==bool(b['site']),'first lookup')
        if not a['site']:
            check(all(a[k]==b[k] for k in a if k!='variant'),'without lookup')
    def describe(p):
        return dict(natural=sum(a['present'] for a,b in p),reverted=sum(b['present'] for a,b in p),
                    no_family_lookup=sum(a['site']==0 for a,b in p),effect=effect(p))
    half=g.COUNT//2
    halves=[describe(pairs[:half]),describe(pairs[half:])]
    total=describe(pairs)
    passed=(all(h['natural']>h['reverted'] for h in halves)
            and total['effect']['sign']['p']<.025)
    return dict(birth=birth,focal=focal,population_sha256=sha256(raw).hexdigest(),
                futures_sha256=sha256(data).hexdigest(),halves=halves,total=total,passed=passed)


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--write',action='store_true')
    rows=[read(i) for i in range(2)]
    g.base.g.family.r.save(g.HERE/'ledger/results.json',rows,a.parse_args().write)
    for r in rows:
        t=r['total']
        print(r['birth'],t['natural'],t['reverted'],t['effect']['sign'],r['passed'])
