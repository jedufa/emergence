"""Stationary event-chain model and finite, mortal transport."""
from argparse import ArgumentParser
import csv
import io
from random import Random
from .. import intervene as v, report as q
from ... import assay as a, report as r, controls

HERE=q.g.HERE/'window'
HAZARDS=(4,8,12,16,24,32,48,64,80,96,112,128)


def tables():
    code=v.selected()
    tables=v.variants(code)
    rivals=dict(controls.alternatives())
    return dict(child=tables['intact'],parent=a.archive.machine(v.edit(code,0,True,2,6),True),
                removed=tables['ablate'],fixed=rivals['two_losses_2_1'],counter=rivals['strength_2_1'])


def transition(t,state,sign,h,error):
    rate=0.
    nxt={}
    for s in (0,2):
        ps=h if s!=sign else 1-h
        for cue in (0,2):
            grab,lo,hi=t[state][cue]
            good=grab*(1-error if s==cue else error)
            for u,prob,gain in ((lo,1-good,-10 if grab else -1),(hi,good,9)):
                if not prob:
                    continue
                for n in range(6):
                    weight=ps*.5*prob*(.8 if n==0 else .04)
                    key=u,s
                    nxt[key]=nxt.get(key,0.)+weight
                    rate+=weight*gain
                    take,u,_=t[u][1]
                    gain-=1+9*take
    a.check(abs(sum(nxt.values())-1)<1e-12,'mass')
    return nxt,rate


def stationary(t,h,error):
    transitions={}
    mass={(0,0):.5,(0,2):.5}
    for _ in range(10000):
        new={}
        rate=0.
        for key,p in mass.items():
            if key not in transitions:
                transitions[key]=transition(t,*key,h,error)
            dst,value=transitions[key]
            rate+=p*value
            for end,w in dst.items():
                new[end]=new.get(end,0.)+p*w
        if sum(abs(new.get(k,0)-mass.get(k,0)) for k in set(mass)|set(new))<1e-13:
            a.check(abs(sum(new.values())-1)<1e-10,'mass drift')
            return rate
        mass=new
    raise ValueError('stationary mass failed to converge')


def search():
    out=io.StringIO()
    variants=tables()
    w=csv.writer(out,lineterminator='\n')
    w.writerow(['switch_512','errors_64',*variants,'margin','eligible'])
    choices=[]
    best=0
    for hazard in HAZARDS:
        for error in range(11):
            rates={k:round(stationary(t,hazard/512,error/64),10) for k,t in variants.items()}
            margin=round(rates['child']-max(rates['parent'],rates['removed']),10)
            valid=int(min(rates[k] for k in ('child','parent','removed'))>=.25)
            w.writerow([hazard,error,*rates.values(),margin,valid])
            if valid:
                choices.append((margin,-hazard,-error,rates))
                best+=int(margin>0)
    m,h,z,vals=max(choices)
    return dict(positive=best,eligible=len(choices),margin=m,switch_512=-h,errors_64=-z,
                rates=vals),out.getvalue()


def tapes(hazard,error):
    rand=Random(49130511).randrange
    for _ in range(4096):
        sign=rand(2)*2
        life=[]
        for i in range(192):
            if rand(512)<hazard:
                sign=2-sign
            paid=2-sign if rand(64)<error else sign
            cue=2*rand(2)
            life.append((cue,paid==cue))
            if i<191 and rand(5)==0:
                life.extend([(1,False)]*(1+rand(5)))
        yield life


def finite(best):
    table=tables()
    scores={k:[] for k in table}
    survived={k:0 for k in table}
    for life in tapes(best['switch_512'],best['errors_64']):
        for k,t in table.items():
            net,alive,*_=a.play(t,(life,),9)
            scores[k].append(net)
            survived[k]+=alive
    return {k:dict(net=sum(terms),survived=survived[k],child_minus=v.compare(
        [x-y for x,y in zip(scores['child'],terms,strict=True)])) for k,terms in scores.items()}


if __name__ == '__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('--write',action='store_true')
    args=cli.parse_args()
    best,grid=search()
    print(best,flush=True)
    r.save(HERE/'grid.csv',grid,args.write)
    if best['positive']:
        best['finite']=finite(best)
        print(best['finite'],flush=True)
    r.save(HERE/'result.json',best,args.write)
