"""Exact episode-independent classifications and five predeclared paired contrasts."""
from argparse import ArgumentParser
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import subprocess
import tempfile
from . import generate as g
from .. import census as c
from ..theory import exact


def founders():
    with tempfile.TemporaryDirectory() as work:
        source=Path(work)/'founders.cpp'
        source.write_text('#define DUMP_FOUNDERS\n'+g.driver())
        data=subprocess.check_output([g.base.build(Path(work),False,source),str(g.START),str(g.END)])
    result={i:[] for i in range(g.START,g.END)}
    for line in data.splitlines():
        i,v=map(int,line.split())
        result[i].append(v)
    c.check(all(len(v)==256 for v in result.values()),'origin count')
    return result


@lru_cache(maxsize=131072)
def audit(v):
    status=exact.classify(v)
    if status:
        c.check(c.p.passes(v),'certificate misses acquisition')
    return status


def initial(v):
    rows=exact.rows_of(v)
    sign=int(rows[0]==4)
    return sign+2*int(rows[0]!=rows[exact.destination(v,0,0,0)])


def classify(samples):
    draws=[]
    paired=[]
    clean=[]
    pools=[]
    carriers=0
    unique=set()
    labels=Counter()
    resident_counts=Counter()
    for r in samples:
        if not r['live']:
            continue
        i=r['id']
        status=audit(r['draw'])
        if c.p.passes(r['draw']):
            paired.append(i)
        if status:
            clean.append(i)
        if status==2:
            draws.append(i)
            labels[initial(r['draw'])]+=1
        found=False
        for v,count in r['hist'].items():
            if c.stage(v,True)!=3:
                continue
            unique.add(v)
            cls=audit(v)
            resident_counts[cls]+=count
            if cls==2:
                found=True
                carriers+=count
        if found:
            pools.append(i)
    for v in unique:
        status=audit(v)
        c.check((exact.first_error(v) is None)==(status>=1),'observer disagrees')
        c.check(exact.universal(v,initial(v))==(status==2),'product disagrees')
    return dict(assigned=len(samples),occupied=sum(bool(x['live']) for x in samples),
                residents=sum(x['live'] for x in samples),paired=paired,clean=clean,exact=draws,
                types_paired=len(unique),exact_pool=pools,exact_residents=carriers,
                paired_by_class=dict(resident_counts),guess=dict(labels))


def compare(groups,tagged):
    contrasts={}
    for arm in ([1,2] if tagged else [1]):
        first=f'1_{arm}_65536'
        refs=[f'{q}_{arm}_65536' for q in (0,8)]
        if arm==2:
            refs.append('1_3_65536')
        for other in refs:
            result=c.compare(set(groups[first]['exact']),set(groups[other]['exact']),groups[first]['assigned'])
            if tagged:
                result['adjusted_p']=min(1.,result['p']*5)
            contrasts[first+'_vs_'+other]=result
    return contrasts


def report(folder,tagged):
    ids=range(g.START,g.END) if tagged else range(c.START,c.END)
    cases=g.CASES if tagged else [(r,1) for r in (0,1,8)]
    rows,digest=c.read(folder,ids,g.CASES if tagged else None)
    if tagged:
        initial=founders()
        founders_with_hits=[i for i in ids if any(audit(v)==2 for v in initial[i])]
        for i in ids:
            for t in c.CUTS:
                r=rows[i,1,3,t]
                c.check(not r['edits'] and r['hist'].keys()<=set(initial[i]),'fixed inheritance')
    else:
        founders_with_hits=[]
    groups={f'{r}_{a}_{t}':classify([rows[i,r,a,t] for i in ids])
            for r,a in cases for t in c.CUTS}
    c.check(not founders_with_hits or all(not set(groups[f'{q}_2_65536']['exact_pool'])
            .intersection(founders_with_hits) for q in (0,1,8)), 'check founder separately')
    return dict(sha256=digest,groups=groups,contrasts=compare(groups,tagged),
                initial_exact_unrestricted=founders_with_hits)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('--confirmation',type=Path)
    args=cli.parse_args()
    print(json.dumps(report(args.confirmation or c.HERE/'ledger',bool(args.confirmation)),
                     sort_keys=True,indent=2))
