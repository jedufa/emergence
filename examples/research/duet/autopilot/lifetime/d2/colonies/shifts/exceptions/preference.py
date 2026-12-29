"""Look at actions before disambiguation, and swap the responding cell's state."""
from collections import Counter
import csv
from concurrent.futures import ProcessPoolExecutor
import argparse
import json
from . import assay as a, ledger
from .report import contrast
from .generate import HERE, IDS, REPEAT

IRREGULAR = list(a.twins(True))
GROUPS = ('keep','reverse','other','unclear')
FIELDS = ['reached','gathered','sampled','both','swap_early','swap_late',
          'same_state_late','exception_errors','change_errors']
for key in GROUPS:
    FIELDS.extend([key,key+'_passed'])


def choice(m, state, old):
    """Two independent reads of the same state, with no transition between."""
    return m[state][1+old][0], m[state][1-old][0]


def probe(m,data):
    a0,b,t,idx = data
    x,y = [],[]
    a.live(m,a0,trace=x)
    a.live(m,b,trace=y)
    a.check(x[:t+1]==y[:t+1], 'unmatched history')
    c = Counter()
    if len(x)<=t:
        return c
    c['reached'] = 1
    if not x[t][1] or x[t][3]<=0:
        return c
    c['gathered'] = 1
    old = a0[t][0]
    row = m[x[t][0]][1+old]
    a.check(x[t+1][0]==row[1], 'loss transition')
    after = choice(m,row[1],old)
    group = 'unclear'
    if choice(m,row[2],old)==(1,0):
        group = {(1,0):'keep',(0,1):'reverse'}.get(after,'other')
    c[group] = 1
    c['exception_errors'] = 1-x[t+1][2]
    c['change_errors'] = 1-y[t+1][2]
    if not all(len(z)>t+2 and (z[t+1][1] or z[t+2][1]) for z in (x,y)):
        return c
    c['sampled'] = 1
    if any(len(z)<=idx[-1] or not all(z[j][2] for j in idx) for z in (x,y)):
        return c
    c['both'] = c[group+'_passed'] = 1
    for label,cut in [('swap_early',idx[0]),('swap_late',idx[-2])]:
        alt = []
        a.live(m,b,trace=alt,inject=(cut,x[cut][0]))
        a.check(alt[:cut]==y[:cut] and alt[cut][0]==x[cut][0], 'intervention')
        c[label] = int(alt[cut][2])
    c['same_state_late'] = int(x[idx[-2]][0]==y[idx[-2]][0])
    return c


def diagnose(m,cases):
    total = Counter()
    for data in cases:
        total.update(probe(m,data))
    a.check(not total['swap_early'] and not total['swap_late'] and
            not total['same_state_late'], 'inconsistent counterfactual')
    return {k:total[k] for k in FIELDS}


def both(code):
    if code == '-':
        return [{k:0 for k in FIELDS} for _ in range(2)]
    m = a.archive.machine(code,1)
    return [diagnose(m,tapes) for tapes in (a.TWINS,IRREGULAR)]


def study(jobs,save=None):
    results = {}
    records = []
    for tag,ids,folder in [('first',IDS,HERE),('repeat',REPEAT,HERE/'repeat')]:
        raw = ledger.read(folder/'ledger',ids)
        with (folder/'assessment.csv').open() as f:
            primary = {(int(r['pool']),int(r['exposed'])):int(r['both'])
                       for r in csv.DictReader(f) if r['condition']=='full'}
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            rows = dict(zip(raw,pool.map(both,[r['code'] for r in raw.values()],chunksize=4),
                            strict=True))
        a.check({k:r[0]['both'] for k,r in rows.items()}==primary, 'primary drift')
        results[tag] = {}
        for j,test in enumerate(('regular','irregular')):
            item = {}
            for n,branch in enumerate(('clean','exposed')):
                values = [rows[i,n][j] for i in ids]
                item[branch] = {k:sum(r[k] for r in values) for k in FIELDS}
                item[branch].update(pools_with_pass=sum(r['both']>0 for r in values),
                        pools_with_keep_pass=sum(r['keep_passed']>0 for r in values),
                        pools_with_reverse_pass=sum(r['reverse_passed']>0 for r in values))
                records.extend([i,n,test,*r.values()] for i,r in zip(ids,values,strict=True))
            item['direction'] = contrast([rows[i,1][j]['both']-rows[i,0][j]['both'] for i in ids])
            results[tag][test] = item
    if save:
        with open(save,'w',newline='') as f:
            out=csv.writer(f,lineterminator='\n')
            out.writerow(['pool','exposed','order',*FIELDS])
            out.writerows(records)
    results['benchmarks'] = {k:diagnose(a.strategy(k),IRREGULAR)
                             for k in ('immediate','ignore','wait','skip')}
    return results


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--jobs',type=int,default=4)
    p.add_argument('--save')
    opt = p.parse_args()
    print(json.dumps(study(opt.jobs,opt.save),sort_keys=True,indent=2))
