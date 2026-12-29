"""Scope counterexample only. The EIMF trials have minimum phase lengths."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from .states import EXAMPLE
from .value import require

HERE=Path(__file__).resolve().parent
OFFERS=HERE.parent/'offers.txt'


def load(raw):
    paths=[[] for _ in range(128)]
    for line in raw.splitlines():
        task,rep,orientation,tick,phase,cue,target,good,_=map(int,line.split())
        if task!=1:
            continue
        path=paths[rep*2+orientation]
        require(tick==len(path) and target==good,'T1 offers')
        path.append((cue,good,phase))
    for path in paths:
        require(len(path)%8==0 and set(x[2] for x in path)=={0,1,2},'packet shape')
        require(all(sum(p==k for _,_,p in path)>=16 for k in range(3)),'short phase')
    return paths


def trace(path,mode):
    """The extra observer sees packet time and history, never a phase label."""
    state=0
    known=None
    skip=False
    data=[]
    for tick,(cue,good,_) in enumerate(path):
        if mode=='sample':
            bit=3*state+1+cue
            gather=(EXAMPLE>>bit)&1
        else:
            if tick%8==0:
                first=True
                gather_middle=not skip
                skip=False
            gather=int(cue>0 or (not cue and gather_middle))
        payment=(6 if good else -10) if gather else -1
        data.append((gather,payment))
        # Only the paid outcome of the chosen action reaches the observer.
        if mode=='sample':
            state=(EXAMPLE>>(12+4*bit+2*(payment>0)))&3
        elif not cue and first:
            first=False
            if gather:
                pays=payment>0
                skip=not pays and (known is None or (mode=='every_start' and known))
                gather_middle=known=pays
    return data


def score(paths,mode):
    hits=[0]*3
    middle=[0]*3
    net=0
    lowest=64
    for path in paths:
        energy=64
        for (cue,good,phase),(gather,change) in zip(path,trace(path,mode),strict=True):
            energy+=change
            lowest=min(lowest,energy)
            if not cue:
                hits[phase]+=gather==good
                middle[phase]+=1
            else:
                require(gather==good,'extreme action')
        net+=energy-64
    require(lowest>0,'finite-schedule death')
    return dict(hits=hits,middle=middle,net=net,minimum_energy=lowest)


def report(file=OFFERS):
    raw=file.read_bytes()
    paths=load(raw)
    values={mode:score(paths,mode) for mode in ('sample','second_only','every_start')}
    base=values['sample']
    require(base['net']==17856 and all(8*s==7*n for s,n in zip(
            base['hits'],base['middle'],strict=True)),'reference transfer')
    for key,extra in (('second_only',[64,0,0]),('every_start',[64,64,64])):
        row=values[key]
        require([a-b for a,b in zip(row['hits'],base['hits'],strict=True)]==extra,'miss attribution')
        require(row['net']==base['net']+9*sum(extra),'energy attribution')
    return dict(offers_sha256=sha256(raw).hexdigest(),rules=values)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--offers',type=Path,default=OFFERS)
    print(json.dumps(report(parser.parse_args().offers),sort_keys=True,indent=2))
