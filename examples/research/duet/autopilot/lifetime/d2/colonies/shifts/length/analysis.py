"""A no-clock check for variable interruptions and a challenge on unseen lengths."""
from argparse import ArgumentParser
from collections import Counter
import json
from hashlib import sha256
from pathlib import Path
from random import Random
import tempfile
from . import generate as g
from ..theory import rules
from ..noise import assay as a

s,d=a.s,a.d
IDS=range(g.START,g.END)
LENGTHS=(3,6,9)
MODES=('second','third','fourth')


def reference(initial=0,constant=False):
    """The first blank switches in reverse mode. An active gap flag prevents repeats."""
    order=list(range(6))
    order[0],order[initial]=order[initial],order[0]
    def row(u,cue):
        state=order[u]
        take=rules.action(state,cue)
        def after(hit):
            if constant and take and not hit:
                child=rules.advance('runs',state,cue,True)^1
            else:
                child=rules.advance('runs',state,cue,bool(hit and take))
            return order.index(child)
        return take,after(0),after(1)
    return tuple(tuple(row(u,c) for c in (-1,0,1)) for u in range(6))


REFS=tuple(reference(i) for i in range(4))


def equivalent(machine,target):
    todo=[(0,0,False)]
    seen=set()
    while todo:
        node=todo.pop()
        if node in seen:
            continue
        seen.add(node)
        x,y,started=node
        for j in ((0,1,2) if started else (0,2)):
            e,b,h=machine[x][j]
            other,w,z=target[y][j]
            if e!=other:
                return False
            todo.append((b,w,True))
            if e and j!=1:
                todo.append((h,z,True))
    return True


def exact(code):
    if code[:8].count('1')<3 or code[:8].count('4')<3:
        return False
    m=d.machine(code,1)
    return any(equivalent(m,x) for x in REFS)


def repeated(machine):
    return tuple(tuple(a.extensions.challenge(None,mode=which,machine=machine,
             all_gaps=n,energy=64)['passes'] for which in MODES) for n in LENGTHS)


def tapes(seed=52418803):
    rng=Random(seed)
    fake=Random(seed+1)
    decoy=list(s.t.POLARITIES)*4
    fake.shuffle(decoy)
    for rep in range(16):
        lens=[rng.choice(LENGTHS) for _ in range(48)]
        cues=[rng.choice((-1,1)) for _ in range(6+48*4)]
        guesses=[fake.randrange(2) for _ in range(sum(lens))]
        for sign,mode in s.t.POLARITIES:
            shadow,r=decoy[rep]
            coin=iter(guesses)
            tape=[(cue,int(cue==sign),int(cue==shadow),0,-1) for cue in cues[:6]]
            for j,n in enumerate(lens):
                if j in (16,32):
                    mode^=1
                    r^=1
                tape.extend([(0,0,0,next(coin),-1) for _ in range(n)])
                if mode:
                    sign=-sign
                if r:
                    shadow=-shadow
                for pos,cue in enumerate(cues[6+4*j:10+4*j]):
                    tape.append((cue,int(cue==sign),int(cue==shadow),0,j if pos==0 else -1))
            yield tuple(tape)


def timed(machine,schedules):
    """Count first-return choices and the first four returns around each change."""
    good=[0]*48
    reached=[0]*48
    for tape in schedules:
        state,energy=0,64
        for cue,pays,_,_,j in tape:
            take,fail,gain=machine[state][1+cue]
            energy+=(-1 if not take else (6 if pays else -10))
            if j>=0:
                reached[j]+=1
                good[j]+=int(take==pays)
            if energy<=0:
                break
            state=gain if take and pays else fail
    return good,reached


def panel(rows,ids,save=None,seed=52418803):
    schedules=list(tapes(seed))
    draws={0:{},1:{}}
    refs={f'runs{i}':v for i,v in enumerate(REFS)}
    refs.update({f'once{i}':reference(2+i,True) for i in range(2)})
    tables=refs.copy()
    for i in ids:
        for enabled in draws:
            v=rows[i,0,enabled,g.CUTS[-1]]['draw']
            if v:
                key=str(enabled)+'-'+v
                draws[enabled][i]=key
                tables[key]=d.machine(v,enabled)
    with tempfile.TemporaryDirectory() as work:
        outcomes,controls,h=s.evaluate(s.build(Path(work)),schedules,tables)
    raw=a.encode(outcomes)
    if save:
        with save.open('xb') as f:
            f.write(raw)
    people={e:{i:a.brief(outcomes[name]['full']) for i,name in group.items()}
            for e,group in draws.items()}
    active,masked=people[1],people[0]
    result=dict(a.compare_sets(active,masked),
        assigned_correct=d.diff([active.get(i,[0])[0]-masked.get(i,[0])[0] for i in ids]),
        tape=h,scores_sha256=sha256(raw).hexdigest(),
        controls={k:a.brief(v) for k,v in controls.items()})
    for name in refs:
        result['controls'][name]=a.brief(outcomes[name]['full'])
    timed_scores={key:timed(table,schedules) for key,table in tables.items()}
    for key,(good,seen) in timed_scores.items():
        full=outcomes[key]['full']
        d.check(all((sum(good[j*16:j*16+16]),sum(seen[j*16:j*16+16]))==
                    (full[f'hit{j}'],full[f'return{j}']) for j in range(3)),'return mismatch')
    result['patterns']={}
    for e,group in draws.items():
        counts=Counter()
        for key in group.values():
            grid=repeated(tables[key])
            counts[''.join(str(k) for row in grid for k in row)]+=1
        series=[[sum(timed_scores[k][index][j] for k in group.values()) for j in range(48)]
                for index in (0,1)]
        result['patterns'][e]=dict(joint=counts,correct=series[0],reached=series[1],
                                  totals=s.sum_scores(group.values(),outcomes))
    result['reference_probes']={n:repeated(m) for n,m in {**s.r.controls(),**refs}.items()}
    return result


def report(folder,save=None,ids=IDS,seed=52418803):
    warm,rows,h=d.read(folder,ids,g.CASES,g.CUTS)
    out={}
    for t in g.CUTS:
        results={}
        hits={}
        for enabled in (0,1):
            group=[rows[i,0,enabled,t] for i in ids]
            results[enabled]=dict(live=sum(r['live'] for r in group),
                    occupied=sum(r['live']>0 for r in group),births=sum(r['born'] for r in group),
                    deaths=sum(r['died'] for r in group),replaced=sum(r['replaced'] for r in group),
                    decisions=sum(r['choices'] for r in group),
                    exact_draws=[r['id'] for r in group if enabled and r['draw'] and exact(r['draw'])])
            if enabled:
                for r in group:
                    num=sum(n for v,n in r['hist'].items() if exact(v))
                    if num:
                        hits[r['id']]=num
        births=d.diff([rows[i,0,1,t]['born']-rows[i,0,0,t]['born'] for i in ids])
        out[t]=dict(groups=results,paired_births=births,carriers=hits if t==g.CUTS[-1] else None)
    return dict(sha256=h,assigned=len(ids),warm=sum(bool(warm[i,65536]['live']) for i in ids),
                cuts=out,assay=panel(rows,ids,save,seed))


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path,nargs='?',default=g.HERE/'ledger')
    cli.add_argument('--save',type=Path)
    args=cli.parse_args()
    print(json.dumps(report(args.folder,args.save),indent=2,sort_keys=True))
