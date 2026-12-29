"""Canonical minimization and an independent physical evaluation of every exact carrier."""
from argparse import ArgumentParser
import json
from pathlib import Path
from .repeat import run as r
from ..census import check

a=r.a
SIGNED=((-1,False),(-1,True),(1,False),(1,True))
FULL=SIGNED+((0,False),)


def canonical(step,initial):
    # Birth has no pending gap. After the first offer arbitrary blanks are possible.
    root=[step(initial,*event) for event in SIGNED]
    todo=[q for _,q in root]
    graph={}
    while todo:
        state=todo.pop()
        if state in graph:
            continue
        graph[state]=[step(state,*event) for event in FULL]
        todo.extend(q for _,q in graph[state])
    group=dict.fromkeys(graph,0)
    while True:
        names={}
        updated={}
        for q,edges in graph.items():
            token=tuple((a,group[t]) for a,t in edges)
            updated[q]=names.setdefault(token,len(names))
        if updated==group:
            break
        group=updated
    reps={k:q for q,k in group.items()}
    ordered=[]
    def label(edges):
        out=[]
        for take,t in edges:
            if group[t] not in ordered:
                ordered.append(group[t])
            out.append((int(take),ordered.index(group[t])))
        return tuple(out)
    rows=[label(root)]
    i=0
    while i<len(ordered):
        rows.append(label(graph[reps[ordered[i]]]))
        i+=1
    return tuple(rows),len(graph)


def organism(code):
    values=list(map(int,code))
    def advance(i,cue,good):
        eat=values[i]>>(1+cue)&1
        dest=values[8+6*i+2*(cue+1)+int(eat and good)]
        return eat,dest
    return advance


def target(state,cue,good):
    sign,reverse,used=state
    if cue==0:
        return 0,(-sign if reverse and not used else sign,reverse,True)
    take=cue==sign
    if take and not good:
        return 1,(-sign,not reverse,False)
    return int(take),(sign,reverse,False)


LABELS={canonical(target,(s,b,False))[0]:(s,b) for s in (-1,1) for b in (False,True)}


def measure(step,start):
    correct=[0]*3
    reached=[0]*3
    net=living=0
    for tape in a.tapes(r.SEED):
        energy=64
        state=start
        for cue,pays,_,_,index in tape:
            take,state=step(state,cue,bool(pays))
            energy+=take*(7 if pays else -9)-1
            if index>=0:
                reached[index//16]+=1
                correct[index//16]+=int(take)==pays
            if energy<=0:
                break
        living+=energy>0
        net+=energy-64
    return dict(correct=correct,reached=reached,survived=living,net=net)


def audit(folder,sample):
    ids=a.IDS if sample=='first' else r.IDS
    cases=a.g.CASES
    if sample=='coverage':
        ids=ids[:256]
        cases=((0,1),)
    _,rows,h=a.d.read(folder,ids,cases,a.g.CUTS)
    inspected=total=0
    carriers=[]
    known={}
    for i in ids:
        record=rows[i,0,1,262144]
        for v,count in sorted(record['hist'].items()):
            total+=1
            # A six-state selective tracker requires three of each action row.
            if v[:8].count('1')<3 or v[:8].count('4')<3:
                continue
            inspected+=1
            key,reachable=canonical(organism(v),0)
            check((key in LABELS)==a.exact(v),'graph certificate disagrees')
            if key not in LABELS:
                continue
            label=LABELS[key]
            if label not in known:
                known[label]=measure(target,(*label,False))
            trial=measure(organism(v),0)
            check(trial==known[label] and len(key)==7,'transfer mismatch')
            carriers.append(dict(pool=i,code=v,copies=count,draw=v==record['draw'],
                                 preferred=label[0],reverse=label[1],reachable=reachable,
                                 minimal=len(key)-1,outcomes=trial))
    return dict(ledger=h,sample=sample,assay_seed=r.SEED,types_by_pool=total,
                inspected=inspected,carriers=carriers,
                pools=len({r['pool'] for r in carriers}),residents=sum(r['copies'] for r in carriers))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--sample',choices=('first','repeat','coverage'),default='first')
    x=p.parse_args()
    print(json.dumps(audit(x.folder,x.sample),indent=2,sort_keys=True))
