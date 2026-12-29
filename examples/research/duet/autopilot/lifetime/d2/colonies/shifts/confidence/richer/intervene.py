"""One-bit intervention and alternative strategies on held-out schedules."""
import argparse
from collections import Counter
import csv
from . import report as q
from .. import assay as a, report as r, controls

POOL = 12000009
SEED = 49120291


def selected():
    with (q.g.HERE/'assessment.csv').open() as f:
        row, = (v for v in csv.DictReader(f) if int(v['pool']) == POOL and v['arm']=='exposed')
    return row['draw']


def edit(code, state, rise, expect, target):
    i = 8+6*state+4+int(rise)
    a.check(int(code[i])==expect,'unexpected original target')
    return code[:i]+str(target)+code[i+1:]


def variants(code):
    t = a.archive.machine(code, True)
    a.check(a.gradient(t,2)==31 and not a.gradient(t,0),'selected signature')
    off = edit(code,2,True,6,2)
    a.check(sum((int(i)^int(j)).bit_count() for i,j in zip(code,off))==1,'one bit')
    return {k:a.archive.machine(v,True) for k,v in (
        ('intact',code),('ablate',off),('loss_only',edit(code,6,False,2,1)),
        ('sham',edit(code,2,True,6,6)))}


def compare(d):
    return dict(n=len(d),wins=sum(x>0 for x in d),losses=sum(x<0 for x in d),
                ties=d.count(0),mean=sum(d)/len(d),total=sum(d),
                paired_se=round(((sum(x*x for x in d)-sum(d)**2/len(d))/
                                ((len(d)-1)*len(d)))**.5,6))


def run(regime, count=4096):
    hazard,error = {'exposed':(16,1),'matched':(121,0),'slow':(16,0)}[regime]
    tables = dict(variants(selected()), **dict(controls.alternatives()))
    scores = {k:[] for k in tables}
    alive = Counter()
    for life in a.tapes(SEED,count,hazard=hazard,error=error):
        for name,t in tables.items():
            net, survived, *_ = a.play(t, (life,),gain=9)
            scores[name].append(net)
            alive[name] += survived
    a.check(scores['intact']==scores['sham'],'sham')
    return {k:dict(net=sum(v),alive=alive[k],
                   intact_minus=compare([x-y for x,y in zip(scores['intact'],v,strict=True)]))
            for k,v in scores.items()}


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--write',action='store_true')
    rows = {k:run(k) for k in ('exposed','matched','slow')}
    r.save(q.g.HERE/'interventions.json',rows,cli.parse_args().write)
    for k,out in rows.items():
        print(k,out['intact']['net'],out['intact']['alive'],out['ablate']['intact_minus'],
              out['loss_only']['intact_minus']['total'])
