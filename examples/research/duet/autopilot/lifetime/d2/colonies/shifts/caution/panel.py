"""Frozen paired panels for the pending-gap diagnostic. No evolved inputs."""
from decimal import Decimal
from hashlib import sha256
from itertools import product
import json
from math import sqrt
from pathlib import Path
from random import Random
import subprocess
import tempfile

HERE=Path(__file__).resolve().parent
SEEDS=(290611790,290612790)
SIZE=2048
RATES=tuple(product((0,1),(0,1,8)))  # denominators 32, 16, respectively
PRIMARY=(1,1)
STARTS=tuple(product((-1,1),(0,1)))
ADAPTIVE=tuple(name+cost for name in ('switch','pending','ready','parity') for cost in ('','_paid'))
FIXED=tuple(name+str(i) for name in ('hold','flip','reset0','reset1','coin') for i in range(2))+('take0',)
POLICIES=ADAPTIVE+FIXED
FIELDS='survived ticks seen right returns hit meals losses changes net8'.split()
KINDS='initial fed even odd'.split()
EFFECT='eligible first no_gap died plus7 plus9 minus7 minus9'.split()


def require(condition,message):
    if not condition:
        raise ValueError(message)


def schedules(seed,size=SIZE):
    cue,changes,shocks,coins=[Random(seed+i) for i in range(4)]
    for _ in range(size):
        events=[]
        for j in range(49):
            n=6
            if j:
                events.append((0,changes.randrange(16),coins.randrange(2)))
                n=1
                while cue.randrange(5):
                    n+=1
            for _ in range(n):
                events.append((cue.choice((-1,1)),shocks.randrange(32),0))
        yield events


def quartet(events,p,q):
    """Construct immutable world records before any policy is run.

    Cross the two signs only after computing the payoff for each starting
    mode. Both signs thus see the same food switches, even after death.
    """
    base=[]
    for mode in (0,1):
        sign=-1
        path=bytearray()
        for cue,draw,coin in events:
            if cue:
                if draw<p:
                    sign=-sign
                path.append(97+(cue+1)+(cue==sign))
            else:
                mode^=draw<q
                if mode:
                    sign=-sign
                path.append(101+coin)
        base.append(bytes(path))
    reverse=bytes.maketrans(b'abcd',b'badc')
    return (*base,*(path.translate(reverse) for path in base))


def build(folder):
    exe=folder/'assay'
    subprocess.run(['g++','-std=c++17','-Wall','-Werror','-O3',str(HERE/'assay.cpp'),'-o',str(exe)],
                   check=True,timeout=120)
    return exe


def unpack(line):
    data=list(map(int,line.split()))
    require(len(data)==len(POLICIES)*len(FIELDS)+len(KINDS)*len(EFFECT),'row size')
    it=iter(data)
    scores={policy:{f:next(it) for f in FIELDS} for policy in POLICIES}
    effects={kind:{f:next(it) for f in EFFECT} for kind in KINDS}
    return scores,effects


def validate(scores,effects,steps):
    for name,row in scores.items():
        n=16 if name in ADAPTIVE else 4
        require(0<=row['survived']<=n,'survival')
        seen=row['seen']
        require(0<=row['hit']<=row['returns']<=48*n and row['hit']<=row['right']<=seen,
                'correct choices')
        require(0<=row['changes']<=row['losses']<=row['meals']<=seen<=(steps-48)*n,
                'harvest balance')
        require(seen<=row['ticks']<=steps*n and
                0<=row['ticks']-seen-row['returns']<=n-row['survived'],'interruption accounting')
        price=int(name.endswith('_paid'))
        expected=8*(7*row['meals']-16*row['losses']-row['ticks'])-price*row['ticks']
        require(expected==row['net8'],'energy conservation')
        if price:
            free=scores[name.removesuffix('_paid')]
            require(all(row[f]<=free[f] for f in FIELDS if f!='net8'),'charged prefix')
    for policy in ('pending','pending_paid'):
        # When the first loss precedes all gaps it swaps the two equally
        # weighted guesses. Thus starting with a set bit can change the
        # number of writes but cannot change the pooled physical scores.
        ready=scores[policy.replace('pending','ready')]
        require(all(ready[f]==scores[policy][f] for f in FIELDS if f!='changes'),'birth balance')
    for e in effects.values():
        require(0<=e['first']<=min(e['eligible'],16),'first occurrence')
        require(e['first']==sum(e[k] for k in EFFECT[2:]),'intervention accounting')
    row=scores['pending']
    require(effects['even']['eligible']+effects['odd']['eligible']==row['changes'],'rule changes')
    terminal=row['losses']-sum(e['eligible'] for e in effects.values())
    require(0<=terminal<=16-row['survived'],'fatal harvests')


def run(exe,tapes):
    raw=b''.join(b' '.join(worlds)+b'\n' for worlds in tapes)
    out=subprocess.check_output([exe],input=raw,timeout=180)
    tallies=[]
    effects={k:dict.fromkeys(EFFECT,0) for k in KINDS}
    for worlds,line in zip(tapes,out.splitlines(),strict=True):
        scores,e=unpack(line)
        validate(scores,e,len(worlds[0]))
        tallies.append(scores)
        for k,r in e.items():
            for key,x in r.items():
                effects[k][key]+=x
    return tallies,effects,dict(tapes=sha256(raw).hexdigest(),tallies=sha256(out).hexdigest())


def sign(wins,losses):
    """Exact two-sided probability, compared with 1/40 before printing."""
    n=wins+losses
    term=tail=1
    for i in range(1,min(wins,losses)+1):
        term=term*(n+1-i)//i
        tail+=term
    bottom=1<<n
    top=min(bottom,2*tail)
    return format(Decimal(top)/Decimal(bottom),'.10E'),40*top<bottom


def comparison(contrast,scale,test=False):
    """One value per independent random tape. Scale to units per life."""
    n=len(contrast)
    total=sum(contrast)
    wins=sum(d>0 for d in contrast)
    losses=sum(d<0 for d in contrast)
    variance=(n*sum(d*d for d in contrast)-total*total)/(n*n*(n-1))
    result=dict(wins=wins,losses=losses,ties=n-wins-losses,
                mean=round(total/(scale*n),9),se=round(sqrt(variance)/scale,9))
    if test:
        prob,small=sign(wins,losses)
        result.update(p=prob,passed=wins>losses and total>0 and small)
    return result


def summarize(rows,effects,primary):
    totals={k:{f:sum(s[k][f] for s in rows) for f in FIELDS} for k in POLICIES}
    fixed={}
    comparisons={}
    for endpoint,units,divisor in (('net8','energy',8),('hit','accuracy',48)):
        best=max(totals[k][endpoint] for k in FIXED)
        names=[k for k in FIXED if totals[k][endpoint]==best]
        fixed[units]=names
        pairs=(('pending','switch'),('pending_paid','switch'),('pending_paid','switch_paid'),
               ('pending','parity'),('pending_paid','parity_paid'),('pending','ready'),
               ('pending',names[0]),('pending_paid',names[0]))
        for a,b in pairs:
            scale=4 if b in FIXED else 1
            d=[s[a][endpoint]-scale*s[b][endpoint] for s in rows]
            test=primary and (a,b)==('pending','switch')
            comparisons.setdefault(a+'-'+b,{})[units]=comparison(d,16*divisor,test)
    return dict(totals=totals,first_losses=effects,best_fixed=fixed,comparisons=comparisons)


def study(exe,seed,size=SIZE):
    draws=list(schedules(seed,size))
    panels={}
    for p,q in RATES:
        worlds=[quartet(tape,p,q) for tape in draws]
        scores,effects,digests=run(exe,worlds)
        if p==0:
            # After a meal, with no gaps or disturbances, a loss is impossible.
            require(not effects['fed']['eligible'],'loss without change')
            for s in scores:
                for fee in ('','_paid'):
                    require(s['ready'+fee]==s['switch'+fee],'quiet ablation')
        item=summarize(scores,effects,(p,q)==PRIMARY)
        panels[f'p{p}_q{q}']=dict(**digests,**item)
    return dict(seed=seed,tapes=size,signed_per_world=sum(len(t)-48 for t in draws),
                returns_per_world=48*size,rates=panels)


def report():
    with tempfile.TemporaryDirectory() as work:
        exe=build(Path(work))
        return {k:study(exe,s) for k,s in zip(('first','repeat'),SEEDS,strict=True)}


if __name__=='__main__':
    print(json.dumps(report(),sort_keys=True,indent=2))
