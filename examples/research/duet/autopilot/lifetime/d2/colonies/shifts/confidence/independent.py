"""Reconcile each primary decision mask and life sum with the standalone scalar evaluator."""
import csv
from . import scalar as s, report as r, ledger as l


def compare(repeat,rich):
    root,ids,_=r.batch(repeat)
    if rich:
        root=r.g.HERE/'richer'
        if repeat:
            root=root/'repeat'
    other=tuple(s.new_lives(repeat))
    raw=s.draws(root/'ledger',rich)
    observed=[]
    for (pool,arm),code in raw:
        table=s.decode(code,9 if rich else 6) if code!='-' else None
        observed.append((pool,arm,code,s.mask(table) if table else 0,s.total(table,other) if table else 0))
    with (root/'assessment.csv').open() as f:
        target=[(int(x['pool']),r.ARMS.index(x['arm']),x['draw'],int(x['pass']),int(x['net']))
                for x in csv.DictReader(f)]
    l.check(observed==target and len(target)==len(ids)*(2 if rich else 3),'scalar discrepancies')
    return len(target)


if __name__ == '__main__':
    for x in (False,True):
        for y in (False,True):
            print('repeat',x,'rich',y,compare(x,y),flush=True)
