"""Plan rank, disjoint evidence blocks, survival certificates and time contrasts."""
import argparse
from itertools import combinations
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
if __package__:
    from .. import compare as k
else:
    sys.path.insert(0,str(HERE.parents[2]))
    from erg_memory.lineage import compare as k

t,b,check=k.t,k.b,k.check
v=t.a.v
SIZES=(792,2048)
CUTS={2048:[(0,2048),(2048,8192)],792:[(0,792),(792,2048),(2048,8192)]}
TERMS=tuple(t.RULES)


def proposals(n):
    plans={}
    for path in sorted((HERE.parents[1]/'plans').glob('partition'+str(n)+'_*.json')):
        p=v.read(path)
        v.check_plan(p)
        check(p['founders']==n,'prefix length')
        plans[path.stem]=p
    return plans


def design(data,n):
    old={key:plan for key,(plan,r) in data.items() if not key.startswith('partition')
         and plan['founders']==n and r['state']=='completed'}
    new=proposals(n)
    check(len(old)=={792:9,2048:4}[n] and len(new)=={792:7,2048:9}[n],'design count')
    nodes=set(b.CONDITIONS)
    expected={frozenset(p) for p in combinations(nodes,2)}
    def edges(panel):
        conditions=v.check_plan(panel)
        main=conditions[panel['control_arm']]
        return {frozenset((main,y)) for y in conditions.values() if y!=main and {main,y}<=nodes}
    seen=set().union(*(edges(p) for p in old.values()))
    missing=expected-seen
    check(len(missing)==34 and not any(
        all(frozenset(pair) in seen for pair in combinations(group,2))
        for group in combinations(nodes,4)),'missing edge cover')
    for p in new.values():
        hits=edges(p)
        check(len(hits)==len(p['arms'])-1 and hits<=missing,'repeated or unplanned link')
        missing-=hits
    check(not missing,'incomplete links')
    terms={name:(tuple(v.check_plan(p).values()),0) for name,p in {**old,**new}.items()}
    _,rank=t.q.reduce_system(terms)
    check(rank==13,'insufficient rank')
    return dict(panels=len(new),existing=len(old),pairs=34,rank=rank,
                arms=sum(len(p['arms']) for p in new.values()))


def collect(data,n):
    cohort=t.a.Cohort(n)
    work={}
    for name,(p,r) in data.items():
        if p['founders']!=n or r['state']!='completed':
            continue
        cohort.add(p,r)
        work[name]=tuple(v.check_plan(p).values()),r['performance']['logical_world_ticks']
    check(n==8192 or set(proposals(n))<=work.keys(),'unobserved plans')
    totals,rank=t.q.reduce_system(work)
    check(rank==13 and set(totals)==set(t.RULES.values()),'prefix rank')
    k.paired(cohort)
    t.q.development(cohort,work,totals)
    return cohort,totals


def difference(large,small):
    c1,z1=large
    c0,z0=small
    check(set(z1)==set(z0) and set(c1.alive)==set(c0.alive),'incompatible arms')
    c=c1.net(c0)
    z={arm:z1[arm]-z0[arm] for arm in z1}
    check(all(value>=0 for value in z.values()),'negative difference')
    k.paired(c)
    t.q.development(c,{},z)
    return c,z


def timing(c,z):
    results={}
    for name in 'BCF':
        left,right=t.RULES[name],t.RULES['L'+name]
        pair=c.pair(left,right)
        check(pair is not None,'missing reading contrast')
        results[name]=t.q.duration.contrast(z[left]-z[right],c.entry[left[0]],
                       c.alive[left],c.alive[right],(pair['losses'],pair['gains']),c.size)
    return dict(work={name:z[t.RULES[name]] for name in TERMS},
                entrants={name:c.entry[t.RULES[name][0]] for name in 'BCF'},
                all_positive=all(x['ticks']>0 for x in results.values()),intact=results)


def proof(c,code,record):
    path=HERE/('proof_'+code+'.json')
    inputs=b.observed(c)
    if record and not path.exists():
        if __package__:
            from ..certificates import search
        else:
            from erg_memory.lineage.certificates import search
        certs=search.solve(inputs)
        doc=dict(codes=b.CODES,margins=inputs,certificates=certs)
        with path.open('x') as out:
            out.write(json.dumps(doc,sort_keys=True,separators=(',',':'))+'\n')
    return b.saved(inputs,path)


def combine(parts,total):
    check(parts and all(set(x)==set(total) for x in parts),'statistic set')
    out={}
    for key in total:
        lo,hi=total[key]['bounds']
        values=[sum(x[key]['bounds'][i] for x in parts) for i in [0,1]]
        attained=[sum(x[key]['attained'][i] for x in parts) for i in [0,1]]
        check(lo<=values[0]<=attained[0]<=attained[1]<=values[1]<=hi,'incompatible bounds')
        out[key]=dict(bounds=values,attained=attained,sharp=values==attained)
    return out


def evaluate(data,n,record=False):
    check(n in CUTS,'unknown cut')
    t.a.analyze(data)  # includes the shared engine and schedule checks
    t.interruption(data)
    for limit in SIZES:
        design(data,limit)
    cohorts={end:collect(data,end) for _,end in CUTS[n]}
    full=b.observed(cohorts[8192][0])
    prior=b.saved(full)
    parts=[]
    tables=[]
    results={}
    for start,end in CUTS[n]:
        code=str(start)+'_'+str(end)
        c,z=cohorts[end] if start==0 else difference(cohorts[end],cohorts[start])
        limits=proof(c,code,record)
        cmp=k.compare(c,limits)
        parts.append(limits)
        tables.append(b.observed(c))
        results[code]=dict(duration=timing(c,z),origins=c.size,
            overlap={k:[r['both'],r['second']] for k,r in cmp['within'].items()},
            signed={k:r['signed'] for k,r in cmp['across'].items()},
            robust=cmp['counts'],more_copy=cmp['more_copy'],majority_copy=cmp['majority_copy'],
            copy_only=cmp['copy_only'],all_sharp=cmp['all_sharp'])
    check(all(sum(column)==val for column,val in zip(zip(*tables,strict=True),full,strict=True)),
          'reassembled margins')
    combined=combine(parts,prior)
    aggregate=k.compare(cohorts[8192][0],combined)
    for key,row in aggregate['within'].items():
        check([sum(r['overlap'][key][i] for r in results.values()) for i in [0,1]]==
              [row['both'],row['second']],'overlap subtraction')
    for key,row in aggregate['across'].items():
        check(sum(r['signed'][key] for r in results.values())==row['signed'],'sign subtraction')
    return dict(blocks=results,combined=aggregate['counts'],
                tightened=sorted(key for key,r in combined.items() if r['bounds']!=prior[key]['bounds']),
                all_sharp=all(x['sharp'] for x in combined.values()))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--cut',type=int,choices=SIZES)
    cli.add_argument('--record',action='store_true')
    args=cli.parse_args()
    data=v.verify()
    if args.cut:
        result=evaluate(data,args.cut,args.record)
        path=HERE/('cut'+str(args.cut)+'.json')
        if args.record:
            with path.open('x') as out:
                out.write(json.dumps(result,sort_keys=True,indent=2)+'\n')
        check(result==v.read(path),'cut results differ')
        print(result['all_sharp'],len(result['tightened']),result['combined'])
    else:
        for size in SIZES:
            print(size,design(data,size))
