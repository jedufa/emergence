"""Contrast counting with changes in public packet layout and actual regime boundaries."""
from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import tempfile
from .. import measure as m
from ..bound import run as bound
from ..extract import extract
from ...confirmation import check as confirm
from ...census import check

HERE=Path(__file__).resolve().parent
TASKS=('fresh','mixed','shifted')
EXAMPLE=888216714664446246


def matches(v,mask):
    # Compare ready-at-birth behavior on every possible T1 cue and middle payoff.
    todo=[(0,0)]
    visited=set()
    while todo:
        state,wait=todo.pop()
        if (state,wait) in visited:
            continue
        visited.add((state,wait))
        for cue in (-1,0,1):
            take=(v>>(3*state+1+cue))&1
            if take!=int(cue>0 or (not cue and wait==0)):
                return False
            for good in ((0,1) if not cue else (int(cue>0),)):
                dest=m.exact.destination(v,state,cue,take and good)&mask
                target=wait if cue else wait-1 if wait else (0 if good else 3)
                todo.append((dest,target))
    return True


def fresh(parent):
    return ''.join(' '.join(map(str,row))+'\n' for row in extract(parent,10500001)).encode()


def panels(path):
    base=m.panels(path)[1]
    result={'fresh':base,'mixed':[],'shifted':[]}
    rng=Random(10500002)
    for rep in range(64):
        pair=base[rep*2:rep*2+2]
        cues=[]
        for phase in range(3):
            nsteps=sum(r[0]==phase for r in pair[0])
            group=[]
            for _ in range(nsteps//16):
                n=rng.choice((2,6))
                group.extend((n,8-n))
            if nsteps%16:
                group.append(4)
            for z in group:
                packet=[0]*z+[-1,1]*((8-z)//2)
                rng.shuffle(packet)
                cues.extend(packet)
        check(len(cues)==len(pair[0]),'lifetime length')
        shifted=cues.copy()
        for phase in (0,1):
            left=max(i for i,r in enumerate(pair[0]) if r[0]==phase and shifted[i]==0)
            right=min(i for i,r in enumerate(pair[0]) if r[0]==phase+1 and shifted[i]==1)
            shifted[left],shifted[right]=shifted[right],shifted[left]
        for life in pair:
            # Decoy middle value is constant in each original packet.
            decoy=[next(r[4] for r in life[k:k+8] if r[1]==0) for k in range(0,len(life),8)]
            mid={r[0]:r[2] for r in life if r[1]==0}
            for key,order in [('mixed',cues),('shifted',shifted)]:
                trial=[]
                for i,(r,cue) in enumerate(zip(life,order,strict=True)):
                    phase=r[0]
                    target=mid[phase] if not cue else int(cue==1)
                    fake=decoy[i//8] if not cue else target
                    trial.append((phase,cue,target,target,fake))
                check(Counter(x[1] for x in trial)==Counter(x[1] for x in life),'cue totals')
                delta=[sum(r[0]==j and r[1]==0 for r in trial)-
                       sum(r[0]==j and r[1]==0 for r in life) for j in range(3)]
                check(delta==([0]*3 if key=='mixed' else [-1,0,1]),'phase count mismatch')
                result[key].append(trial)
    return result


def pack(panel,task):
    return ''.join(f'{task} {k//2} {k%2} {i} {p} {c} {t} {g} {d}\n'
                   for k,life in enumerate(panel)
                   for i,(p,c,t,g,d) in enumerate(life)).encode()


def read_draws():
    rows,h=m.c.read(m.HERE/'ledger',range(m.START,m.END),m.CASES)
    groups={}
    census={}
    for task,mode in m.CASES:
        mask=3 if mode else 1
        name=f'{task}_{mode}'
        samples=groups[name]={}
        pools={}
        for i in range(m.START,m.END):
            r=rows[i,task,mode,65536]
            if not r['live']:
                continue
            samples[i]=(r['draw'],mask)
            if task==1:
                amount=sum(n for v,n in r['hist'].items() if matches(v,mask))
                if amount:
                    pools[i]=amount
        if task==1:
            census[name]=dict(residents=sum(pools.values()),pools=pools)
    target=confirm.g.HERE
    archived=json.loads((target/'results.json').read_text())['groups']['1_1_65536']['exact']
    draws={}
    for path in sorted((target/'ledger').glob('*.txt')):
        for line in path.read_text().splitlines():
            if line.split(None,4)[1:4]==['1','1','65536']:
                r=m.c.decode(line)
                if r['id'] in archived:
                    check(m.exact.classify(r['draw'])==2,'missing past strategy')
                    draws[r['id']]=(r['draw'],3)
    check(len(draws)==81,'past sample')
    groups['pause']=draws
    return groups,census,h


def report(path):
    tests=panels(path)
    groups,census,h=read_draws()
    tables=set.union(*(set(g.values()) for g in groups.values()))
    exact={pair for pair in tables if matches(*pair)}
    check((EXAMPLE,3) in exact,'example')
    out=dict(ledger=h,schedule=sha256(path.read_bytes()).hexdigest(),census=census,
             exact={k:[i for i,v in group.items() if v in exact] for k,group in groups.items()},
             tests={})
    for left,right in [('fresh','mixed'),('shifted','fresh')]:
        raw=pack(tests[left],1)+pack(tests[right],2)
        source={1:tests[left],2:tests[right]}
        with tempfile.TemporaryDirectory() as work:
            twin=Path(work)/'dual'
            twin.write_bytes(raw)
            scores,_=m.evaluate(tables,source,twin)
        two,_=bound.scalar(raw)
        for t,key in enumerate((left,right),1):
            sizes=bound.scheduled([[r[:4] for r in life] for life in source[t]])
            metrics=[bound.metrics(y,sizes) for y in two[t-1].values()]
            floor=max(f for _,f,e in metrics if e)
            best=max(net for net,_,_ in metrics)
            full=scores[EXAMPLE,3,t][0]
            check(all(scores[v,mask,t][0]==full for v,mask in exact),'counter mismatch')
            sums={}
            for name,group in groups.items():
                net=win=joint=0
                total=Counter()
                for v,mask in group.values():
                    row=scores[v,mask,t][0]
                    total.update(row)
                    f=min(Fraction(row[k],sizes['middle'][j]) for j,k in enumerate(('second','third'),1))
                    hits=f>=floor+Fraction(1,10) and 10*row['edges']>=9*sizes['extreme']
                    net+=row['net']>best
                    win+=hits
                    joint+=hits and row['net']>best
                sums[name]=dict(n=len(group),above_net=net,ten_points=win,both=joint,totals=total)
            values=dict(tapes=sha256(pack(source[t],1)).hexdigest(),sizes=sizes,
                        two_state=dict(energy=best,middle=str(floor)),counter=full,groups=sums)
            if key in out['tests']:
                check(values==out['tests'][key],'reordered panel mismatch')
            out['tests'][key]=values
    return out


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--extract',type=Path)
    p.add_argument('--offers',type=Path,default=HERE/'offers.txt')
    x=p.parse_args()
    if x.extract:
        with x.offers.open('xb') as f:
            f.write(fresh(x.extract))
    else:
        print(json.dumps(report(x.offers),indent=2,sort_keys=True))
