"""When did fixed-input retention, terminal response and path compatibility appear?"""
import argparse
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from . import reverse as z

a,check,HERE=z.a,z.check,z.HERE
PROPERTIES=('retained','changed','directed','joint')


@lru_cache(maxsize=3000)
def measure(pair):
    branches=z.readouts(pair)
    l,r=branches
    check(len(l)==len(r)==305 and l[:9]==r[:9],'prefix mismatch')
    equal=[x[0]==y[0] for x,y in zip(l[9:],r[9:],strict=True)]
    check(equal==sorted(equal),'difference after convergence')
    changed=l[-1][2]!=r[-1][2]
    direct=all(side[-1][2]==winner and side[-1][1].count(max(side[-1][1]))==1
               for side,winner in zip(branches,(0,5),strict=True))
    joint=direct and all(x[2]==y[2]==step[0] for x,y,step in
                         zip(l[:-1],r[:-1],a.tape()[:-1],strict=True))
    check(not changed or not equal[-1],'winner without a difference')
    check((a.evaluate(pair)==0)==joint,'conditional and strict tests differ')
    return dict(retained=not equal[-1],changed=changed,directed=direct,joint=joint)


def history(bits):
    check(bits and bits[-1],'terminal miss')
    gains=[i for i in range(1,len(bits)) if bits[i] and not bits[i-1]]
    losses=[i for i in range(1,len(bits)) if bits[i-1] and not bits[i]]
    check(len(gains)-len(losses)==1-int(bits[0]),'gain balance')
    return dict(initial=bits[0],gains=len(gains),losses=len(losses),
                first=bits.index(True),start=gains[-1] if gains else 0)


def substitutions(old,new,last,partner):
    common=min(len(old),len(new))
    changes=a.difference(old,new)
    def test(value):
        return measure(a.canonical((value,partner)))
    variants=dict(before=old,after=new,shared=new[:common]+old[common:],
                  width=old[:common]+new[common:])
    positions=changes['positions']
    # Restore a shared group only if its post-change values still match.
    if positions and all(j+1<len(last) and new[j+1]==last[j+1] for j in positions):
        restored=list(last)
        for j in positions:
            restored[j+1]=old[j+1]
        variants['restored_group']=''.join(restored)
    if changes['widths'][0]!=changes['widths'][1] and len(last)==len(new):
        variants['restored_width']=last[:common]+old[common:]
    return dict(**changes,tests={key:test(v) for key,v in variants.items()})


def path_report(forms,path,partner):
    observations=[measure(a.canonical((s,partner))) for _,_,s in path]
    out={}
    for key in PROPERTIES:
        h=history([x[key] for x in observations])
        k=h['start']
        h['tick']=forms[path[k][0]].tick
        if k:
            tests=substitutions(path[k-1][2],path[k][2],path[-1][2],partner)
            check(not tests['tests']['before'][key] and tests['tests']['after'][key],'lost gain')
            h['transition']=tests
        out[key]=h
    return out


def cohort(forms,ids):
    calls={}
    for u in sorted(set(ids),key=lambda u:(forms[u].tick,u)):
        member=forms[u]
        x=measure(a.canonical(member.pair))
        check((member.code==0)==x['joint'],'native call')
        calls[u]=x
    counts={}
    for prop in PROPERTIES:
        hits=[u for u,k in calls.items() if k[prop]]
        first=forms[hits[0]].tick if hits else None
        counts[prop]=dict(count=len(hits),first_tick=first,
                          first_person=hits[0] if hits else None,
                          pairs=len({a.canonical(forms[u].pair) for u in hits}))
    return dict(people=len(calls),pairs=len({a.canonical(forms[u].pair) for u in calls}),
                calls=counts,digest=sha256(json.dumps(calls,sort_keys=True).encode()).hexdigest())


def preserved(path,step):
    """Distinguish descent through a physical marker from a continuous site value."""
    j,=step['changes']['positions']
    k=next((k for k,(u,i,x) in enumerate(path) if (u,i)==(step['uid'],step['side'])),None)
    if k is None:
        return None
    return all(j+1<len(s) and s[j+1]==step['new'][j+1] for u,i,s in path[k:])


def carrier_counts(forms,ids,markers):
    totals=[]
    for step in markers:
        copies=people=preserved_copies=intact_people=0
        for u in ids:
            values=[preserved(a.chain(forms,2*u+i),step) for i in (0,1)]
            copies+=sum(x is not None for x in values)
            people+=any(x is not None for x in values)
            preserved_copies+=sum(x is True for x in values)
            intact_people+=any(values)
        totals.append(dict(physical=copies,people=people,continuous=preserved_copies,
                           continuous_people=intact_people))
    return totals


def report(work):
    data,forms=a.report(work)
    measure.cache_clear()
    check(a.aggregate(data)==json.loads((HERE/'summary.json').read_bytes()),'source drift')
    entry=[u for u,l,r in json.loads(a.n.m.first.native.old.SOURCE.read_bytes())['entry']]
    target=forms[a.UID]
    markers=[link['last_transition'] for link in data['links']]
    paths=[a.chain(forms,2*a.UID+i) for i in (0,1)]
    reports=[path_report(forms,path,target.pair[1-i]) for i,path in enumerate(paths)]
    check(all(r['joint']['tick']==m['tick'] for r,m in zip(reports,markers,strict=True)),
          'different joint transitions')
    samples=dict(entry=entry,parents=[x//2 for x in target.donors],
                 path=[u for path in paths for u,i,x in path])
    checks=dict(entry=entry,earlier=[data['hits'][0]['uid']],target=[a.UID])
    return dict(paths=reports,cohorts={k:cohort(forms,v) for k,v in samples.items()},
                continuity={k:carrier_counts(forms,v,markers) for k,v in checks.items()},
                single=[measure(a.canonical((s,'s'))) for s in target.pair],
                plan_sha256=sha256((HERE/'ORIGIN.md').read_bytes()).hexdigest())


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work',type=Path,required=True)
    observed=report(cli.parse_args().work)
    check(observed==json.loads((HERE/'origin.json').read_bytes()),'origin drift')
    print("Both physical paths, conditional responses and donation markers match.")
