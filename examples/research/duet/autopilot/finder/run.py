"""One threshold. Development measurements only, with an out-of-sample lock."""
from pathlib import Path
from fractions import Fraction as Q
import argparse, json, itertools
from prospect.build import sha
from prospect.sim import read_data,encode,require
from prospect.panel import inputs,fixed_file

HERE=Path(__file__).parent
WINDOWS=(1,3,6,24)
RATES='births spent hurt old parent_fees gathering switches to_food to_rest wins losses credit regret good bad earned lost gathers risk probes different favors avoids same weak additions deletions point_changes up_attempts down_attempts'.split()
MEANS='active breeders silent links copied power silent_power masked largest oldest wide deep'.split()
STRUCT='prior curve gap carriers rise fall both only_prior only_gap mixed'.split()
def features(tape,c):
    """No branch, survival flag, identifier or challenge may enter this function."""
    require(len(tape)==24 and c['living']>0,'need full mild history')
    f={'share/'+key:Q(c[key],c['living']) for key in STRUCT}
    for size in WINDOWS:
        part=tape[-size:]
        def total(k): return sum(int(z[k]) for z in part)
        decisions=total('decisions')
        require(decisions>0,'invalid mild history')
        for k in RATES: f[f'per_decision/{k}/{size}']=Q(total(k),decisions)
        for k in MEANS: f[f'window_mean/{k}/{size}']=Q(total(k),size)
        f[f'signed_response/{size}']=Q(total('favors')-total('avoids'),total('probes') or 1)
    return f

def sample(source):
    rows=inputs(source)
    entry=[r for r in rows if r['living']]
    x={}
    for r in entry:
        start=read_data(source/'data'/f"{r['seed']}.z")['start']
        x[r['seed']]=features(start['development'],start['census'])
    y={r['seed']:int(bool(r['end'])) for r in entry}
    return rows,x,y

def metric(tp,fp,p):
    return Q(2*tp, tp+fp+p or 1)
def fit(values,labels):
    require(set(values)==set(labels) and labels,'invalid training set')
    buckets={}
    for k,v in values.items():
        b=buckets.setdefault(v,[0,0]);b[labels[k]]+=1
    grid=sorted(buckets)
    n=len(labels); positive=sum(labels.values()); negative=n-positive
    left_pos=left_neg=0
    best=None
    for i in range(len(grid)+1):
        for direction,tp,fp in [('ge',positive-left_pos,negative-left_neg),('lt',left_pos,left_neg)]:
            rank=(-metric(tp,fp,positive),fp,i,direction)
            if best is None or rank<best[0]: best=rank,i,direction
        if i<len(grid):
            a,b=buckets[grid[i]]; left_neg+=a; left_pos+=b
    _,i,direction=best
    cutoff=grid[0] if not i else grid[-1]+1 if i==len(grid) else (grid[i-1]+grid[i])/2
    return dict(direction=direction,cutoff=str(cutoff))

def predict(v,rule):
    return int((v>=Q(rule['cutoff']))==(rule['direction']=='ge'))
def measure(y,preds):
    require(set(y)==set(preds) and all(t in (0,1) for t in preds.values()),'prediction coverage')
    alarms=sorted(k for k in y if preds[k] and not y[k])
    misses=sorted(k for k in y if y[k] and not preds[k])
    p=sum(y.values());tp=p-len(misses);fp=len(alarms)
    return dict(n=len(y),positive=p,tp=tp,fp=fp,fn=len(misses),tn=len(y)-p-fp,
        flagged=sorted(k for k in y if preds[k]),misses=misses,false_alarms=alarms,
        precision=str(Q(tp,tp+fp)) if tp+fp else None,recall=str(Q(tp,p)) if p else None,
        f1=str(metric(tp,fp,p)))

def discover(X,y):
    folds={}
    for label in (0,1):
        ks=sorted((s for s in y if y[s]==label),key=lambda s:sha(f'feature-fold/{s}'.encode()))
        if len(ks)<5: return dict(selected=None,reason='fewer than five per class')
        folds.update({s:i%5 for i,s in enumerate(ks)})
    columns=sorted(next(iter(X.values())))
    require(all(sorted(x)==columns for x in X.values()),'feature drift')
    candidates=[]
    for col in columns:
        preds={}
        for i in range(5):
            labels={s:y[s] for s in y if folds[s]!=i}
            rule=fit({s:X[s][col] for s in labels},labels)
            preds.update({s:predict(X[s][col],rule) for s in X if folds[s]==i})
        m=measure(y,preds)
        candidates.append(dict(feature=col,f1=m['f1'],tp=m['tp'],fp=m['fp'],fn=m['fn']))
    candidates.sort(key=lambda c:(-Q(c['f1']),c['fp'],c['feature']))
    col=candidates[0]['feature']
    rule=dict(feature=col,**fit({s:X[s][col] for s in y},y))
    return dict(selected=rule,cross_validation=candidates,folds={str(k):v for k,v in folds.items()})

def freeze(source,target,audit=False):
    rows,x,y=sample(source)
    model=discover(x,y)
    locked=dict(plan=sha((HERE/'PLAN.md').read_bytes()),algorithm=sha(Path(__file__).read_bytes()),
         calibration=sha((source/'origins.csv').read_bytes()),training_origins=[r['seed'] for r in rows],
         n=len(y),positives=sum(y.values()),**model)
    if not audit: target.mkdir(parents=True,exist_ok=True)
    fixed_file(target/'lock.json',encode(locked)+b'\n',audit)
    return locked

def test(source,target,audit=False):
    frozen=(target/'lock.json').read_bytes()
    model=json.loads(frozen)
    require(model['algorithm']==sha(Path(__file__).read_bytes()) and model['plan']==sha((HERE/'PLAN.md').read_bytes()),
            'algorithm or design changed')
    rows,x,y=sample(source)
    require(not set(model['training_origins']).intersection(r['seed'] for r in rows),'overlapping origins')
    entry=[r for r in rows if r['living']]
    guesses={'structural':{r['seed']:r['forecast'] for r in entry},
             'behavioral':{r['seed']:r['behavioral'] for r in entry},
             'either':{r['seed']:max(r['forecast'],r['behavioral']) for r in entry},
             'all':{s:1 for s in x},'none':{s:0 for s in x}}
    rule=model['selected']
    if rule: guesses['locked']={s:predict(v[rule['feature']],rule) for s,v in x.items()}
    same=[g for g,v in guesses.items() if g!='locked' and v==guesses.get('locked')]
    r=dict(rule=rule,lock=sha(frozen),test=sha((source/'origins.csv').read_bytes()),starts=len(rows),
           entrants=len(y),identical_decisions=same,metrics={g:measure(y,v) for g,v in guesses.items()})
    fixed_file(target/'evaluation.json',encode(r)+b'\n',audit)
    return r
if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=['freeze','test'])
    cli.add_argument('source',type=Path)
    cli.add_argument('target',type=Path)
    cli.add_argument('--audit',action='store_true')
    a=cli.parse_args()
    (freeze if a.action=='freeze' else test)(a.source,a.target,a.audit)
    print(a.action,'complete')
