"""Exploratory paired decisions at fixed exposure, irrespective of survival."""
from collections import Counter
import csv
import json
from pathlib import Path
from .report import IDS, HERE, c, a, r, g, check

LENGTHS=(1,3,6,9)
TOTALS=('answers','ready','paired')
KEYS=['all','full3','full6','full9','strict']
KEYS.extend(f'{name}{n}' for n in LENGTHS for name in TOTALS)


def equal(machine,grid):
    out=Counter()
    # 0 = unreached, 1 = wrong, 2 = correct in the physical replay.
    observed=bytearray()
    for tape in grid:
        state=gap=0
        alive=True
        balance=64
        for cue,pays,first in tape:
            take,fail,gain=machine[state][1+cue]
            if first:
                check(gap in (3,6,9),'duration drift')
                out['asked']+=1
                correct=int(take==pays)
                out['all']+=correct
                out['full'+str(gap)]+=correct
                out['prefix']+=int(correct and alive)
                out['reached']+=alive
                observed.append((1+correct)*alive)
            gap=0 if cue else gap+1
            balance+=take*(7 if pays else -9)-1
            alive=alive and balance>0
            state=gain if take and pays else fail
    check(out['asked']==3072,'exposure changed')
    return out,bytes(observed)


def partition(left,right):
    """Split scheduled successes by whether both copies reached a position."""
    result=Counter()
    for x,y in zip(left,right,strict=True):
        if x and y:
            result['shared']+=1
            result['original']+=x-1
            result['coverage']+=y-1
        else:
            result['only_original']+=x==2
            result['only_coverage']+=y==2
    return result


def probes(machine):
    totals=Counter()
    strict=True
    for gap in LENGTHS:
        for mode in a.MODES:
            result=a.a.extensions.challenge(None,mode=mode,machine=machine,
                                            learn=1,test=gap,energy=512)
            check(result['complete']==result['pairs'],'avoidable death')
            for key in TOTALS:
                totals[key+str(gap)]+=result[key]
            strict=strict and bool(result['passes'])
    totals['strict']=int(strict)
    return totals


def fixed(tapes,gap):
    """Keep every signed cue and consequence, replacing only the intervening blanks."""
    check(gap in (6,9),'unseen length')
    out=[]
    for tape in tapes:
        new=[]
        for cue,pays,first in tape:
            if cue:
                if first:
                    new.extend([(0,0,0)]*gap)
                new.append((cue,pays,first))
        check(len(new)==198+48*gap,'exposure drift')
        out.append(new)
    return out


def study():
    groups=[]
    tapes=c.tapes(52418833)[3]
    constant={n:fixed(tapes,n) for n in (6,9)}
    with (HERE/'counts.csv').open() as f:
        evidence={(int(t['pool']),int(t['included'])):t for t in csv.DictReader(f)}
    check(len(evidence)==2*len(IDS),'missing comparison')
    records=[]
    visible=[]
    sources=[]
    for arm,(folder,ids,cases) in enumerate(((Path(r.__file__).parent,r.IDS,g.CASES),
                                            (HERE,IDS,((0,1),)))):
        _,entries,digest=a.d.read(folder/'ledger',ids,cases,g.CUTS)
        sources.append(digest)
        rows={}
        matched={}
        present=set()
        for i in IDS:
            row=entries[i,0,1,g.CUTS[-1]]
            proof=evidence[i,arm]
            check(bool(row['live'])==bool(int(proof['present'])),'different draw')
            if not row['live']:
                rows[i]=Counter()
                continue
            present.add(i)
            machine=a.d.machine(row['draw'],1)
            outcomes,matched[i]=equal(machine,tapes)
            check((outcomes['prefix'],outcomes['reached'])==
                  (int(proof['correct']),int(proof['reached'])),'prefix drift')
            for n,panel in constant.items():
                scores,_=equal(machine,panel)
                for key in ('prefix','all','reached'):
                    outcomes[f'fixed{n}_{key}']=scores[key]
            outcomes.update(probes(machine))
            rows[i]=outcomes
        records.append(matched)
        visible.append(present)
        groups.append(rows)
    check(visible[0]==visible[1],'unmatched opportunities')
    results={}
    extra=[f'fixed{n}_{key}' for n in constant for key in ('prefix','all','reached')]
    for key in KEYS+extra:
        x,y=[[rows[i][key] for i in IDS] for rows in groups]
        results[key]=dict(original=sum(x),coverage=sum(y),
                          change=a.d.diff([b-v for v,b in zip(x,y,strict=True)]))
    n=len(visible[0])
    both=[partition(records[0][i],records[1][i]) for i in sorted(visible[0])]
    counts=sum(both,Counter())
    for arm,key in enumerate(('original','coverage')):
        check(counts[key]+counts['only_'+key]==sum(x['prefix'] for x in groups[arm].values()),
              'shared positions do not add up')
    overlap=dict(counts,among_present=a.d.diff([x['coverage']-x['original'] for x in both]))
    return dict(overlap=overlap,ledgers=sources,assigned=len(IDS),present=n,returns=n*3072,
                returns_per_length=n*1024,history_pairs_per_length=n*56,
                answers_per_length=n*224,outcomes=results)


if __name__=='__main__':
    print(json.dumps(study(),sort_keys=True,indent=2))
