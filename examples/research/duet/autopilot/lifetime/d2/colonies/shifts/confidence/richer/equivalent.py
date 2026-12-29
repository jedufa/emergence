"""Finite behavior classes on the full externally offered input alphabet."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from . import benefit as b
from .. import assay as a, report as r

# A refused offer cannot produce a positive rise. A blank can never pay.
# Enumerate no-rise and rise potential at both signed cues, plus blank.
SYMBOLS=((0,False),(0,True),(1,False),(2,False),(2,True))


def canonical(code, k):
    t=a.archive.machine(code,True)
    transitions=[]
    for row in t:
        out=[]
        for cue,pays in SYMBOLS:
            take,miss,hit=row[cue if k==0 else 2-cue]
            out.append((take,hit if take and pays else miss))
        transitions.append(tuple(out))
    colors=(0,)*8
    for _ in range(9):
        labels={}
        sig=[tuple((action,colors[u]) for action,u in x) for x in transitions]
        update=tuple(labels.setdefault(item,len(labels)) for item in sig)
        if update==colors:
            break
        colors=update
    else:
        raise ValueError('unstable partition')
    # Deterministic breadth-first numbering from the birth class.
    start=colors[0]
    queue=[start]
    names={start:0}
    model=[]
    for u in queue:
        row=[]
        for action,w in sig[colors.index(u)]:
            if w not in names:
                names[w]=len(names)
                queue.append(w)
            row.extend([action,names[w]])
        model.append(''.join(map(str,row)))
    return tuple(model)


def classify():
    records=defaultdict(list)
    for repeat in (False,True):
        for pool,items in b.targets(repeat).items():
            for n,code in items:
                t=a.archive.machine(code,True)
                for k in a.SIGNS:
                    if a.gradient(t,k)==31:
                        shape=canonical(code,k)
                        a.check(len(shape)>=4,'minimum')
                        records[shape].append((pool,k-1,-n,code))
    life=json.loads((b.q.g.HERE/'lives.json').read_text())['12000095']
    example=canonical(life['code'],0)
    count=Counter()
    for model,entries in records.items():
        count[str(len(model))]+=len(entries)
    classes=[]
    for model,cases in sorted(records.items(),key=lambda x:(-len({y[0] for y in x[1]}),x[0])):
        classes.append(dict(states=len(model),model=model,pools=sorted({y[0] for y in cases}),
                            tables=len(cases),bodies=sum(y[2] for y in cases),
                            signs=sorted({y[1] for y in cases}),example=model==example))
    return dict(classes=classes,by_states=dict(count),distinct=len(classes))


if __name__ == '__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('--write',action='store_true')
    counts=classify()
    r.save(b.q.g.HERE/'equivalent.json',counts,cli.parse_args().write)
    print(counts['distinct'],counts['by_states'])
    print(next(x for x in counts['classes'] if x['example']))
