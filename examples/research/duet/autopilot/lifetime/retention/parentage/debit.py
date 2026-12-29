"""Join earlier parent payments to later action changes in the surviving archive."""
from argparse import ArgumentParser
import json
from pathlib import Path
from . import measure as m

HERE,check=m.HERE,m.check
FOCAL=174174


def calendar(data,body):
    ref=json.loads((HERE.parent/'activation/summary.json').read_bytes())['native']['births']
    check(m.sha256(body).hexdigest()==ref,'birth receipt')
    first=data['first_child']
    times=dict(enumerate(map(int,body.splitlines()),first))
    check(len(times)==len(data['donors']),'clock')
    children={}
    for u,sides in enumerate(data['donors'],first):
        for slot in sides:
            p=slot//2
            if p>=first:
                check(times[p]<times[u] and (p,times[u]) not in children,'invalid family')
                children[p,times[u]]=u
    return times,children


def verified_fees(data,times,directory):
    a,b=[(directory/(mode+'.fees')).read_bytes() for mode in m.n.d5.MODES]
    check(a==b,'different fee files')
    charges={}
    for line in a.splitlines():
        tick,p,u,before,fee,final=map(int,line.split())
        check((p,tick) not in charges and fee in (0,1) and before-final==15+fee
              and final>=45 and times[u]==tick and
              p in (slot//2 for slot in data['donors'][u-data['first_child']]),'fee identity')
        charges[p,tick]=(before,fee,final)
    check(len(charges)==2*len(data['donors']),'both sides')
    sources={mode:(directory/(mode+'.fee_source')).read_text().strip() for mode in m.n.d5.MODES}
    return charges,dict(sources=sources,sha256=m.sha256(a).hexdigest())


def account(events,times,children,charges):
    eligible={(uid,t) for uid,t in children if t>times[uid]+1 and t<72000}
    seen=set()
    paid=[]
    for e in events:
        start=times[e.uid]
        check(e.tick==start+e.choice,'age')
        check(e.child==children.get((e.uid,e.tick),0),'parent event')
        key=e.uid,start+e.start
        if key in children:
            check(key in eligible and key not in seen,'payment eligibility')
            before,fee,final=charges[key]
            check((e.stale,e.ordinary)==(before,final),'different balance change')
            seen.add(key)
            paid.append((children[key],e))
    return eligible,paid


def measure(eligible,paid):
    strict=[(u,e) for u,e in paid if min(e.lead,e.gap)>0]
    out={}
    for threshold in m.CUTS:
        band=[(u,e) for u,e in strict if m.delay(e)>=threshold]
        cases={}
        for u,e in band:
            for label,flag in (('all',True),('actual_parent',e.child),('copy_parent',e.shadow),
                               ('actual_lives',e.alive>e.lives),('copy_lives',e.alive<e.lives)):
                if flag:
                    cases.setdefault(label,[]).append((u,e))
        out[str(threshold)]={key:dict(
            probes=len(g),births=len({u for u,e in g}),actors=len({e.uid for u,e in g}),
            decisions=len({(e.uid,e.tick) for u,e in g}),longest=max(m.delay(e) for u,e in g))
            for key,g in cases.items()}
    return dict(eligible=len(eligible),switched=len(paid),ties=len(paid)-len(strict),
                unchanged=len(eligible)-len(paid),strict=out)


def report(work,births,fees):
    data=json.loads(m.first.native.old.SOURCE.read_bytes())
    times,children=calendar(data,births.read_bytes())
    key=str(m.FOCUS)
    raw=m.first.paired(work,key+'.forks')
    prior=json.loads((HERE/'summary.json').read_bytes())['archives'][key]
    check(m.sha256(raw).hexdigest()==prior['sha256'],'source edits')
    row=next(x for x in m.n.d5.assignments() if x['seed']==key)
    c,events=m.split(raw,row,prior['coverage'])
    charges,receipt=verified_fees(data,times,fees)
    eligible,paid=account(events,times,children,charges)
    other={(u,t) for u,t in eligible if u!=FOCAL}
    excluded=[(b,e) for b,e in paid if e.uid!=FOCAL]
    targets=[dict(uid=e.uid,earlier_child=b,earlier_tick=times[b],choice=e.choice,
                  delay=m.delay(e),tick=e.tick,side=m.effect(e))
             for b,e in paid if m.delay(e)>=6 and m.effect(e) and min(e.lead,e.gap)>0]
    check(c.switched==prior['coverage']['switched'],'total')
    def subset(which,records,fee):
        return measure({k for k in which if charges[k][1]==fee},
                       [(u,e) for u,e in records if e.stale-e.ordinary==15+fee])
    return dict(all=measure(eligible,paid),without_174174=measure(other,excluded),
                pure=subset(eligible,paid,0),pure_without_174174=subset(other,excluded,0),
                combined=subset(eligible,paid,1),receipt=receipt,delayed_parent_probes=len(targets))


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('--births',type=Path,required=True)
    cli.add_argument('--work',type=Path,required=True)
    cli.add_argument('--fees',type=Path,required=True)
    cli.add_argument('--record',action='store_true')
    args=cli.parse_args()
    path=HERE/'debit.json'
    text=json.dumps(report(args.work,args.births,args.fees),sort_keys=True,indent=2)+'\n'
    if args.record:
        path.write_text(text)
    check(path.read_bytes()==text.encode(),'different payment census')
