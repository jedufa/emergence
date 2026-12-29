"""Count intermediate transmissions by descent using both directions of the graph."""
import argparse
from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
from .. import measure as m

HERE = Path(__file__).resolve().parent
check = m.check


def paths(data, ticks):
    first = data['first_child']
    check(len(ticks)==len(data['donors']) and list(ticks)==sorted(ticks),'birth sequence')
    clock = dict(enumerate(ticks,first))
    labels = {2*u+i:s for u,l,r in data['entry'] for i,s in enumerate((l,r))}
    parents = {}
    for u,sides in enumerate(data['donors'],first):
        parents[u] = tuple(x//2 for x in sides)
        check(len(set(parents[u]))==2 and all(parent<u and clock.get(parent,57600)<clock[u]
              for parent in parents[u]),'chronology')
        for side,source in enumerate(sides):
            labels[2*u+side] = labels[source]
    return clock,labels,parents


def forward(data, roots):
    # Simultaneous traversal, keeping genealogical and copy labels separate.
    first = data['first_child']
    tree = {u:1<<i for i,u in enumerate(roots)}
    masks = {2*u+s:1<<(2*i+s) for i,u in enumerate(roots) for s in (0,1)}
    seen = defaultdict(set)
    ledger = defaultdict(dict)
    for u,sides in enumerate(data['donors'],first):
        for s,token in enumerate(sides):
            tree[u]=tree.get(u,0)|tree.get(token//2,0)
            mask=masks.get(token,0)
            if not mask:
                continue
            slot=2*u+s
            masks[slot]=masks.get(slot,0)|mask
            while mask:
                index=(mask & -mask).bit_length()-1
                root=2*roots[index//2]+index%2
                ledger[root][slot]=ledger[root].get(token,0)+1
                mask &= mask-1
        members=tree[u]
        while members:
            i=(members & -members).bit_length()-1
            seen[roots[i]].add(u)
            members &= members-1
    return seen,ledger


def backward(data, roots):
    # Each child slot has exactly one source. Later copies have disjoint
    # subtrees even where both sides reach the same physical individual.
    target=set(roots)
    first=data['first_child']
    copies={}
    families={}
    depth=defaultdict(int)
    count=defaultdict(int)
    last=defaultdict(int)
    endpoints={u:1<<i for i,u in enumerate(data['last'])}
    strand_end={2*u+s:b for u,b in endpoints.items() for s in (0,1)}
    for u in range(first+len(data['donors'])-1,first-1,-1):
        if u in target:
            families[u]=endpoints.get(u,0).bit_count()
        for s,source in enumerate(data['donors'][u-first]):
            p=source//2
            slot=2*u+s
            if u in target:
                copies[slot]=(count[slot],depth[slot],last[slot],strand_end.get(slot,0).bit_count())
            endpoints[p]=endpoints.get(p,0)|endpoints.get(u,0)
            strand_end[source]=strand_end.get(source,0)|strand_end.get(slot,0)
            count[source]+=1+count[slot]
            depth[source]=max(depth[source],depth[slot]+1)
            last[source]=max(last[source],u,last[slot])
    return families,copies


def inspect(data,ticks,pairs):
    clock,labels,parents=paths(data,ticks)
    focal={u for p,u in pairs}
    check(all(p in parents[u] for p,u in pairs),'non-parent')
    times={clock[u] for u in focal}
    controls=defaultdict(list)
    for u,t in clock.items():
        if t in times and u not in focal:
            controls[t].append(u)
    roots=sorted(focal|{u for group in controls.values() for u in group})
    people,ledger=forward(data,roots)
    families,copies=backward(data,roots)
    last=set(data['last'])
    def describe(u,s):
        slot=2*u+s
        later=ledger[slot]
        recipients={v//2 for v in later}
        endpoints=len(last & (recipients|{u}))
        maximum=max(later.values(),default=0)
        final=max(recipients,default=0)
        check((len(later),maximum,final,endpoints)==copies[slot],'copy count drift')
        check(families[u]==len(last & people[u]),'family count drift')
        check(all(labels[v]==labels[slot] for v in later),'sequence drift')
        return dict(nonempty=labels[slot]!='s',transmissions=len(later),
                    recipients=len(recipients),depth=maximum,last_birth=clock.get(final),
                    endpoint=endpoints)
    children={p for ps in parents.values() for p in ps}
    def child_record(u):
        return dict(child=u,tick=clock[u],parent=u in children,family=families[u],
                    copies=[describe(u,0),describe(u,1)])
    rows={u:child_record(u) for u in roots}
    summary=[]
    matched=[]
    for p,u in sorted(pairs,key=lambda z:z[1]):
        side=parents[u].index(p)
        group=controls[clock[u]]
        own=rows[u]['copies'][side]
        other=rows[u]['copies'][1-side]
        later={(q,w) for q,w in pairs if clock[w]>clock[u] and q in people[u]}
        slots=ledger[2*u+side].keys()|{2*u+side}
        receive={w for q,w in later if (2*q in slots or 2*q+1 in slots)}
        give={w for q,w in later if 2*w+parents[w].index(q) in slots}
        check(give<=receive,'lost copy')
        summary.append(dict(parent=p,child=u,tick=clock[u],side=side,own=own,partner=other,
                            parent_again=rows[u]['parent'],family=families[u],
                            later_family=sorted({w for q,w in later}),
                            later_receiver=sorted(receive),later_donation=sorted(give),
                            controls=group))
        if group:
            case=[int(rows[u]['parent']),int(bool(own['transmissions'])),int(bool(families[u])),
                  int(bool(own['endpoint']))]
            peers=[int(rows[v]['parent']) for v in group]
            both=[z for v in group for z in rows[v]['copies']]
            ctrl=[Fraction(sum(peers),len(group)),
                  Fraction(sum(bool(z['transmissions']) for z in both),len(both)),
                  Fraction(sum(bool(families[v]) for v in group),len(group)),
                  Fraction(sum(bool(z['endpoint']) for z in both),len(both))]
            matched.append((case,ctrl))
    rates={}
    for i,name in enumerate(('became_parent','passed_copy','pedigree_endpoint','copy_endpoint')):
        if matched:
            mean=Fraction(sum(c[i] for c,g in matched),len(matched))
            base=sum(g[i] for c,g in matched)/len(matched)
            rates[name]=dict(case=str(mean),control=str(base),difference=str(mean-base))
    return dict(events=summary,matched=len(matched),control_children=len(roots)-len(focal),
                rates=rates,controls=[rows[u] for u in roots if u not in focal])


def aggregate(out):
    rows=out['events']
    fields=('nonempty','depth','endpoint')
    totals=dict(events=len(rows),became_parent=sum(e['parent_again'] for e in rows),
                matched=out['matched'],controls=out['control_children'],rates=out['rates'])
    for label in ('later_family','later_receiver','later_donation'):
        totals[label]=sum(bool(e[label]) for e in rows)
    for side in ('own','partner'):
        samples=[e[side] for e in rows]
        totals[side]={field:sum(bool(x[field]) for x in samples) for field in fields}
        totals[side]['max_depth']=max(x['depth'] for x in samples)
        totals[side]['longest_chain']=max(samples,key=lambda x:x['depth'])
    return totals


def report(raw):
    prior=json.loads((HERE.parent/'descent.json').read_bytes())
    ref=json.loads((HERE.parents[1]/'activation/summary.json').read_bytes())['native']['births']
    check(sha256(raw).hexdigest()==ref,'birth receipt')
    ticks=list(map(int,raw.splitlines()))
    data=json.loads(m.first.native.old.SOURCE.read_bytes())
    out={}
    for key,table in [('stale',prior['stale'][str(m.FOCUS)]),('reset',prior['reset'])]:
        pairs={(r['parent'],r['child']) for r in table['pairs']}
        check(m.descent.trace(data,pairs)==table,'previous endpoint receipt')
        out[key]=aggregate(inspect(data,ticks,pairs))
    return out


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--births',type=Path,required=True)
    cli.add_argument('--record',action='store_true')
    args=cli.parse_args()
    out=report(args.births.read_bytes())
    path=HERE/'chains.json'
    body=json.dumps(out,indent=2,sort_keys=True)+'\n'
    if args.record:
        path.write_text(body)
    check(path.read_bytes()==body.encode(),'ledger drift')
    for key,record in out.items():
        print(key,record['matched'],record['controls'],record['rates'])
