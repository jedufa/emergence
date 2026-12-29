"""Reconcile endpoint tests and the paired sign statistics."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from math import comb
from . import assay as a, ledger
from .generate import HERE, IDS, REPEAT
from functools import partial


def contrast(xs):
    up,down = sum(x>0 for x in xs),sum(x<0 for x in xs)
    n = up+down
    p = min(1.,2*sum(comb(n,k) for k in range(min(up,down)+1))/(1<<n))
    return dict(win=up, loss=down, tie=len(xs)-n, total=sum(xs), p=p,
                passes=(up>down and sum(xs)>0 and p<0.025))


def study(jobs=4, save=None, repeat=False):
    ids = REPEAT if repeat else IDS
    folder = HERE/'repeat' if repeat else HERE
    base = ledger.read(folder/'ledger',ids)
    keys = list(base)
    codes = [base[k]['code'] for k in keys]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        results = dict(zip(keys,pool.map(partial(a.examine,repeat=repeat),codes,chunksize=4),strict=True))
    tapes = list(a.schedules(7312902)) if repeat else a.TAPES
    ref = {k:a.evaluate(a.strategy(k),'full',tapes)
           for k in ('immediate','wait','ignore','skip','fixed')}
    fields = list(ref['wait'])
    controls = a.TREATMENTS
    def score(i,n,t,k):
        return results[i,n].get(t,{}).get(k,0)
    if save:
        with open(save,'w',newline='') as f:
            writer = csv.writer(f,lineterminator='\n')
            writer.writerow(['pool','exposed','present','condition',*fields])
            for i,n in keys:
                for t in controls:
                    writer.writerow([i,n,int(bool(results[i,n])),t,*[score(i,n,t,k) for k in fields]])
    arms = {}
    for n,group in enumerate(('clean','exposed')):
        totals = {t:{k:sum(score(i,n,t,k) for i in ids) for k in fields} for t in controls}
        counts = [score(i,n,'full','both') for i in ids]
        arms[group] = dict(totals=totals, any=sum(x>0 for x in counts), perfect=counts.count(64),
                           max_cases=max(counts), beats_best=sum(score(i,n,'full','net')>
                           max(s['net'] for s in ref.values()) for i in ids))
    primary = {k:contrast([score(i,1,'full',k)-score(i,0,'full',k) for i in ids])
               for k in ('net','both')}
    return dict(primary=primary, arms=arms, reference=ref, assigned=len(ids))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--jobs',type=int,default=4)
    p.add_argument('--save')
    p.add_argument('--repeat',action='store_true')
    opt = p.parse_args()
    print(json.dumps(study(opt.jobs,opt.save,opt.repeat),indent=2,sort_keys=True))
