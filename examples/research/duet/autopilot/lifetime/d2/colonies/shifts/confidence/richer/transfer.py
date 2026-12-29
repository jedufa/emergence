"""Finite energy including costs and missed opportunities. See TRANSFER.md."""
from argparse import ArgumentParser
from random import Random
from . import benefit as b
from .. import controls as c, report as r, assay as a

CASES=('original','cleaner','twice')
MODES=('intact','decoy','silent','recent','masked','sham')
N=512
LENGTH=192


def schedules(regime,count=N):
    x=Random(49140501).randrange
    y=Random(49140502).randrange
    for _ in range(count):
        sign,decoy=2*x(2),2*y(2)
        switches=(41+x(40),113+x(40))
        dummy=(41+y(40),113+y(40))
        limit=1 if regime=='cleaner' else 2
        life=[]
        for i in range(1,LENGTH+1):
            u,v=x(32),y(32)
            if (i in switches if regime=='twice' else u==0):
                sign=2-sign
            if (i in dummy if regime=='twice' else v==0):
                decoy=2-decoy
            pay=2-sign if x(16)<limit else sign
            alt=2-decoy if y(16)<limit else decoy
            k=2*x(2)
            period=0
            if regime=='twice':
                period=1 if switches[0]<=i<switches[0]+12 else 2 if switches[1]<=i<switches[1]+12 else 0
            life.append((k,k==pay,k==alt,period))
            if i<LENGTH and x(5)==0:
                life.extend([(1,False,False,0)]*(1+x(5)))
        yield tuple(life)


def assess(t,lives,mode='intact'):
    correct=[0,0,0]
    reached=earned=alive=0
    short=mode in ('recent','masked')
    for life in lives:
        z,e=0,64
        history=[]
        for k,good,decoy,period in life:
            if short:
                z=0
                for cue,success in history:
                    take,lo,hi=t[z][cue]
                    z=hi if success and (take or mode=='recent') else lo
            take,lo,hi=t[z][k]
            if k!=1:
                correct[period]+=take==good
                reached+=1
            rise=take and good
            e+=19*rise-9*take-1
            if e<=0:
                break
            if short:
                history=history[-1:]+[(k,rise)]
            if mode=='decoy':
                rise=take and decoy
            elif mode=='silent':
                rise=False
            z=hi if rise else lo
            if mode=='sham':
                saved=z
                z=0
                z=saved
        earned+=e-64
        alive+=e>0
    return dict(correct=sum(correct),first=correct[1],second=correct[2],net=earned,
                survived=alive,reached=reached,scheduled=LENGTH*len(lives))


def run(regime):
    lives=tuple(schedules(regime))
    rivals={k:assess(t,lives) for k,t in c.alternatives()}
    best={k:max(v[k] for v in rivals.values()) for k in ('net','correct','survived')}
    selected={}
    for repeat in (False,True):
        for pool,ordered in b.targets(repeat).items():
            code=ordered[0][1]
            t=a.archive.machine(code,True)
            values={k:assess(t,lives,k) for k in MODES}
            a.check(values['intact']==values['sham'],'sham')
            selected[str(pool)]=values
    assigned=N*LENGTH
    totals={k:{field:sum(x[k][field] for x in selected.values()) for field in rivals['refuse']}
            for k in MODES}
    gaps=[x['intact']['correct']-max(x['decoy']['correct'],best['correct']) for x in selected.values()]
    return dict(regime=regime, representative_count=len(selected), rivals=rivals,totals=totals,
                strongest=best, strongest_advantage_pp=round(100*max(gaps)/assigned,6),
                passing=sum(10*i>=assigned for i in gaps),by_pool=selected,
                ten_pp_over_decoy=sum(10*(x['intact']['correct']-x['decoy']['correct'])>=assigned
                                      for x in selected.values()),
                beat_best_net=sum(x['intact']['net']>best['net'] for x in selected.values()),
                beat_fixed_net=sum(x['intact']['net']>max(v['net'] for k,v in rivals.items()
                                                          if k.startswith('two_losses'))
                                   for x in selected.values()))


if __name__ == '__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('--write',action='store_true')
    args=cli.parse_args()
    for regime in CASES:
        out=run(regime)
        r.save(b.q.g.HERE/(regime+'.json'),out,args.write)
        print(regime, out['strongest_advantage_pp'], out['passing'],out['ten_pp_over_decoy'],
              out['beat_best_net'],out['beat_fixed_net'],flush=True)
