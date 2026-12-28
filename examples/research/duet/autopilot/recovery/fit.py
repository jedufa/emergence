"""One-feature forecasts, leave-one-origin-out tuning, and matched prospective evaluation."""
from fractions import Fraction
from itertools import groupby

FEATURES='duration living energy rich neighbors ready_pairs minority'.split()
def value(row,k):
    return int(row[k])*(-1 if k=='duration' else 1)
def predict(row,rule): return int(2*value(row,rule['feature'])>=rule['twice_cutoff'])
def mistakes(rows,rule): return sum(predict(r,rule)!=int(bool(r['end'])) for r in rows)

def threshold(rows,k):
    if not rows: raise ValueError('no training cases')
    grid=sorted(set(value(r,k) for r in rows))
    candidates=[(v+u,u-v) for v,u in zip(grid,grid[1:])]+[(2*grid[0],0),(2*grid[-1]+2,0)]
    def score(cand):
        point,width=cand
        return mistakes(rows,dict(feature=k,twice_cutoff=point)),-width,point
    t,w=min(candidates,key=score)
    return dict(feature=k,twice_cutoff=t)
def fit(rows):
    seeds=sorted({r['origin'] for r in rows})
    if len(seeds)<2: raise ValueError('at least two origins needed')
    models=[]
    for k in FEATURES:
        rule=threshold(rows,k)
        errors=[]
        for seed in seeds:
            train=[r for r in rows if r['origin']!=seed]
            test=[r for r in rows if r['origin']==seed]
            errors.append(mistakes(test,threshold(train,k)))
        models.append(dict(**rule,training_errors=mistakes(rows,rule),left_out_errors=sum(errors),folds=errors))
    chosen=min(models,key=lambda m:m['left_out_errors'])
    return dict(selected=chosen['feature'],models=models,origins=seeds,n=len(rows))
def calls(frames,models):
    return {str(t):{rule['feature']:predict(dict(**row,duration=t),rule) for rule in models}
            for t,row in frames.items()}
def compare(rows,locked):
    result={}
    for rule in locked['models']:
        k=rule['feature']
        by_seed={}
        for seed,group in groupby(sorted(rows,key=lambda r:r['origin']),key=lambda r:r['origin']):
            items=list(group)
            by_seed[str(seed)]=[mistakes(items,rule),len(items)]
        error=sum((Fraction(n,d) for n,d in by_seed.values()),Fraction(0))/len(by_seed) if by_seed else None
        result[k]=dict(errors=mistakes(rows,rule),n=len(rows),seeds=by_seed,mean_origin_error=str(error) if by_seed else None)
    return result
