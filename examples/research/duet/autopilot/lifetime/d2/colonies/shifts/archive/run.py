"""Recount all residents at all archived checkpoints. No new simulation or selection."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import product
from hashlib import sha256
from pathlib import Path
import json

from . import probe as p

HERE = Path(__file__).resolve().parent
PINS = {
    'initial':'6021aa3c4aaa8dc56d8803cd6cb25a0b2e216eaa3dfaff45f37c9f44603f36a6',
    'even':'10d62197b1ce544fc102898e1e90a96e92fbf9ae72c540ab5873bf79653a2881',
    'mixed':'e81315f2625cc8f3ffb236eedbf8ba1476c4fbb697b7347e61f801a6551b745d',
}
CUTS = (4096,16384,65536)
GAPS = ((1,1),(2,2),(2,5),(5,2),(5,5))
LEVELS = (*p.STAGES,'natural_ready','natural','unfiltered','no_first_paired')


def records(source, condition):
    raw = (source/'residents.txt').read_bytes() if condition=='initial' else b''.join(
        (source/condition/f'{j}.txt').read_bytes() for j in range(4))
    p.check(sha256(raw).hexdigest()==PINS[condition], 'archive drift')
    start = 4000000 if condition=='initial' else 5000000
    expected = product(range(start,start+512), (0,1), CUTS)
    for line,key in zip(raw.splitlines(),expected,strict=True):
        i,m,c,t,b,d,disp,n,extra,pop,idx,*gs=map(int,line.split())
        p.check(key==(i,m,c) and len(gs)==pop==256+b-d-disp and 0<=pop<=256, 'census order')
        p.check(0<=idx<pop if pop else idx==-1, 'sample')
        p.check(t<=c and (not pop or t==c) and 0<=extra<=n<=t*256 and (m or not extra), 'ticks')
        yield i,m,c,gs,(gs[idx] if pop else None)


def tabulate(rows):
    totals, any_pair, all_pairs = Counter(), Counter(), Counter()
    pool_any, pool_all, draws, drawn_all = Counter(), Counter(), Counter(), Counter()
    maximum, sampled, others = Counter(), [], []
    triggers = {}
    for i,programs,draw in rows:
        highest = Counter({k:0 for k in LEVELS})
        for result, weight in programs.items():
            for k,v in zip(p.COLUMNS,result,strict=True):
                totals[k] += v*weight
                if k in highest:
                    highest[k]=max(highest[k],v)
                    any_pair[k] += weight*int(v>0)
                    all_pairs[k] += weight*int(v==8)
        if draw is not None:
            maximum[highest['paired']] += 1
            pool_any.update({k:int(v>0) for k,v in highest.items()})
            pool_all.update({k:int(v==8) for k,v in highest.items()})
            draws.update(draw)
            drawn_all.update({k:int(draw[k]==8) for k in LEVELS})
            if highest['paired']==8:
                others.append(i)
            if draw['passes']:
                sampled.append(str(i))
            if highest['paired']:
                triggers[str(i)] = highest['paired']
    p.check(totals['passes']==all_pairs['paired'] and draws['passes']==len(sampled),'endpoint totals')
    return dict(pairs=totals,any_pair=any_pair,all_pairs=all_pairs,pool_any=pool_any,
                pool_all=pool_all,draw=draws,draw_all=drawn_all,positive_maxima=triggers,
                max_distribution={str(k):v for k,v in maximum.items()},carrier_ids=others,
                draw_ids=sampled)


@lru_cache(maxsize=32768)
def classify(machine):
    return tuple(p._panel(machine,*gap) for gap in GAPS)


def score(rows,active):
    groups = [[] for _ in GAPS]
    occupied = residents = 0
    successes = {}
    for i,gs,draw in rows:
        occupied += int(bool(gs))
        residents += len(gs)
        counts = [Counter() for _ in GAPS]
        for g,weight in Counter(gs).items():
            scores = classify(p.program(g,active))
            for j,result in enumerate(scores):
                counts[j][result] += weight
                if result[-1]:
                    p.check(p.candidate(g,active,GAPS[j][1]),'fast screen dropped a hit')
                    successes.setdefault(str(i),{}).setdefault(str(g),[]).append(list(GAPS[j]))
        for j,gap in enumerate(GAPS):
            data = p.assess(draw,active,*gap) if draw is not None else None
            groups[j].append((i,counts[j],data))
    return dict(assigned=len(rows),occupied=occupied,residents=residents,full=successes,
                scores={f'{a}_{b}':tabulate(group)
                        for (a,b),group in zip(GAPS,groups,strict=True)})


def report(source):
    out = {}
    for mode in PINS:
        group = defaultdict(list)
        for i,m,c,gs,draw in records(source,mode):
            group[m,c].append((i,gs,draw))
        out[mode] = {str(c):{arm:score(group[m,c],m) for m,arm in enumerate(('masked','active'))}
                     for c in CUTS}
    return dict(sha256=PINS,archive=out)


def validate(doc):
    p.check(doc['sha256']==PINS and set(doc['archive'])==set(PINS),'sources')
    for cuts in doc['archive'].values():
        p.check(set(cuts)==set(map(str,CUTS)),'checkpoints')
        for groups in cuts.values():
            p.check(set(groups)=={'active','masked'},'arm coverage')
            for label,group in groups.items():
                n = group['occupied']
                p.check(group['assigned']==512 and 0<=n<=512 and
                        n<=group['residents']<=256*n,'population')
                p.check(set(group['scores'])=={f'{a}_{b}' for a,b in GAPS},'gap coverage')
                for r in group['scores'].values():
                    p.check(sum(r['max_distribution'].values())==n and
                            len(r['positive_maxima'])==r['pool_any']['paired'],'pool counts')
                    for k in LEVELS:
                        p.check(r['pool_all'][k]<=r['pool_any'][k]<=n and
                                r['all_pairs'][k]<=r['any_pair'][k]<=group['residents'] and
                                r['draw_all'][k]<=r['pool_all'][k]<=r['all_pairs'][k],
                                'nesting')
                    for key in ('pairs','draw'):
                        v=r[key]
                        p.check(v['intact']+v['swapped']==4*v['ready'] and
                                v['recent']==2*v['ready'],'counterfactual sums')
                        p.check(label=='active' or v['distinct']==0,'masked alias')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--source',type=Path,default=HERE.parents[1]/'extra')
    cli.add_argument('--record',action='store_true')
    args=cli.parse_args()
    result=report(args.source)
    validate(result)
    path=HERE/'results.json'
    if args.record:
        with path.open('x') as out:
            out.write(json.dumps(result,sort_keys=True,indent=2)+'\n')
    p.check(json.loads(path.read_bytes())==result,'recount disagreement')
    for mode,measure in result['archive'].items():
        for arm,group in measure[str(CUTS[-1])].items():
            main=group['scores']['1_1']
            print(mode,arm,group['occupied'],group['residents'],main['draw_all']['paired'],
                  main['pool_all']['paired'],main['all_pairs']['paired'])
