"""Compare interruptions with the same total length and different residues."""
from argparse import ArgumentParser
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import subprocess
import tempfile
from ..repeat import run as repeat
from ...census import check

a=repeat.a
HERE=Path(__file__).resolve().parent
TRIPLES=((3,3,3),(1,4,4),(2,2,5),(3,6,9),(4,7,7),(2,5,11))
METRICS=('correct','energy','survival','returns','initial','reached')


def tapes(seed):
    rng,order=Random(seed),Random(seed+100)
    grid=[[] for _ in TRIPLES]
    for _ in range(16):
        cues=[rng.choice((-1,1)) for _ in range(198)]
        indices=sum((order.sample(range(3),3) for _ in range(16)),[])
        for group,triple in zip(grid,TRIPLES):
            for sign,mode in a.s.t.POLARITIES:
                tape=[(x,int(x==sign),0) for x in cues[:6]]
                for i,k in enumerate(indices):
                    tape.extend([(0,0,0)]*triple[k])
                    mode^=int(i in (16,32))
                    if mode:
                        sign=-sign
                    tape.extend((x,int(x==sign),int(j==0)) for j,x in enumerate(cues[6+4*i:10+4*i]))
                check(len(tape)==198+16*sum(triple),'duration drift')
                group.append(tape)
    return grid


def reachable(m):
    # Return only states immediately after a signed choice.
    pending=[(0,False)]
    reached,after=set(),set()
    while pending:
        state,started=pending.pop()
        if (state,started) in reached:
            continue
        reached.add((state,started))
        for k in ((0,1,2) if started else (0,2)):
            eat,miss,hit=m[state][k]
            for target in ((miss,hit) if eat and k!=1 else (miss,)):
                if k!=1:
                    after.add(target)
                pending.append((target,True))
    return after


def profile(m):
    lengths=set()
    functional=False
    for start in reachable(m):
        visited={}
        state=start
        while state not in visited:
            visited[state]=len(visited)
            state=m[state][1][1]
        lengths.add(len(visited)-visited[state])
        bits={}
        state=start
        for n in range(1,10):
            state=m[state][1][1]
            bits[n]=m[state][0][0]+2*m[state][2][0]
        if (bits[1] in (1,2) and all(bits[n]==bits[1] for n in (2,4,5))
                and all(bits[n]==3-bits[1] for n in (3,6,9))):
            functional=True
    return sorted(lengths),functional


def scalar(m,panel,hold=False):
    totals=[0]*6
    for tape in panel:
        health=64
        state=0
        anchor=None
        reached=False
        for cue,good,first in tape:
            take,miss,hit=m[state][1+cue]
            cost=-1+take*(7 if good else -9)
            health+=cost
            totals[1]+=cost
            if first:
                totals[0]+=take==good
                totals[3]+=1
                if not reached:
                    totals[4]+=take==good
                    totals[5]+=1
                    reached=True
            if health<=0:
                break
            state=hit if good and take else miss
            if cue:
                anchor=None
            elif anchor is None:
                anchor=state
            elif hold:
                state=anchor
        totals[2]+=health>0
    return totals


def score(samples,grid):
    data=[]
    for panel in grid:
        for tape in panel:
            data.append(str(len(tape)))
            data.extend(f'{x} {y} {z}' for x,y,z in tape)
    data.extend(f'{7 if e else 3} {v}' for _,e,v in samples)
    raw=('\n'.join(data)+'\n').encode()
    with tempfile.TemporaryDirectory() as work:
        exe=Path(work)/'matched'
        subprocess.run(['g++','-std=c++17','-Wall','-Werror','-O3',HERE/'matched.cpp','-o',exe],check=True)
        result=subprocess.check_output([exe],input=raw)
    lines=result.splitlines()
    check(len(lines)==len(samples)*8,'missing rows')
    rows={}
    for i,(idx,e,v) in enumerate(samples):
        m=a.d.machine(v,e)
        lengths,fun=profile(m)
        row=dict(pool=idx,active=e,periods=''.join(map(str,lengths)),three=int(3 in lengths),
                 functional=int(fun))
        for n in range(8):
            values=list(map(int,lines[8*i+n].split()))
            if i%199==0:
                machine=a.d.machine(v,1-e) if n==7 else m
                check(values==scalar(machine,grid[n if n<6 else 3],n==6),'scalar mismatch')
            check(0<=values[0]<=values[3]<=3072 and 0<=values[4]<=values[5]<=64 and
                  0<=values[2]<=64,'bad rate')
            row.update({name+str(n):v for name,v in zip(METRICS,values,strict=True)})
        rows[idx,e]=row
    return rows,sha256(raw).hexdigest(),sha256(result).hexdigest()


def summarize(rows):
    out={}
    common=sorted({i for i,e in rows if (i,1-e) in rows})
    for e in (0,1):
        active=[v for (_,k),v in rows.items() if k==e]
        counts=Counter(r['periods'] for r in active)
        totals={k:[sum(r[k+str(n)] for r in active) for n in range(8)] for k in METRICS}
        out[str(e)]=dict(n=len(active),periods=dict(counts),three=sum(r['three'] for r in active),
                         functional=sum(r['functional'] for r in active),totals=totals,
                         freeze=a.a.compare([r['correct6']-r['correct3'] for r in active]),
                         toggle=a.a.compare([r['correct7']-r['correct3'] for r in active]))
    def contrasts(ids):
        def difference(i,n,key):
            return rows[i,1][key+str(n)]-rows[i,0][key+str(n)]
        def summary(key,n):
            return a.a.compare([difference(i,n+1,key)+difference(i,n+2,key)-2*difference(i,n,key)
                                for i in ids])
        return dict(n=len(ids),margin=[sum(difference(i,n,'correct') for i in ids) for n in range(8)],
                    twice_off_minus_multiple={key:[summary(key,n) for n in (0,3)] for key in METRICS})
    out['paired']=contrasts(common)
    for k in ('three','functional'):
        for b in (0,1):
            out[k+str(b)]=contrasts([i for i in common if rows[i,1][k]==b])
    return out


def run(folder,replica,save):
    ids=repeat.IDS if replica else a.IDS
    seed=52418833 if replica else 52418823
    _,records,h=a.d.read(folder,ids,a.g.CASES,a.g.CUTS)
    samples=[(i,e,r['draw']) for i in ids for e in (0,1)
             if (r:=records[i,0,e,262144])['live']]
    rows,raw,result=score(samples,tapes(seed))
    if save:
        with save.open('x') as out:
            w=csv.DictWriter(out,fieldnames=list(next(iter(rows.values()))),lineterminator='\n')
            w.writeheader()
            w.writerows(rows.values())
    return dict(ledger=h,inputs=raw,scores=result,seed=seed,groups=summarize(rows))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--repeat',action='store_true')
    p.add_argument('--save',type=Path)
    x=p.parse_args()
    print(json.dumps(run(x.folder,x.repeat,x.save),indent=2,sort_keys=True))
