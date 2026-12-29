"""Reconstruct challenge durations by disjoint quarter, preserving paired fates."""
from argparse import ArgumentParser
import json
from pathlib import Path
from . import design as d
from .. import study as s

v,t,k=s.v,s.t,s.keys
check=v.require
CUTS=(2048,4096,6144,8192)
GROWTH='BCF'
XKEYS=tuple('X'+x for x in GROWTH)


def verify(exports=None):
    old,extra,previous=s.verify()
    data=v.verify(d.HERE)
    plans=d.plans()
    s.previous.joint({**old,**extra,**previous},data,order=tuple(plans))
    for name,p in plans.items():
        check(p==v.read(d.HERE/'plans'/(name+'.json')),'design drift')
        if name in data:
            spec,rec=data[name]
            check(p==spec and rec['source_revision']==d.SOURCE,'wrong revision')
    if exports is not None:
        check(s.check_exports.check_all(exports,data)==len(data),'export count')
    return old,previous,data


def subset(cohort,totals):
    # Keep only margins and pairs known at all four boundaries.
    c,z=s.project(cohort,totals)
    for code in GROWTH:
        left=k[code]
        right=k['X'+code]
        c.alive[right]=cohort.alive[right]
        z[right]=totals[right]
        joint=cohort.intersection(left,right)
        check(joint is not None,'missing exchange pair')
        c.shared[frozenset((left,right))]=joint
        c.pair(left,right)
    return c,z


def cut(n,old,previous,data):
    if n in (2048,8192):
        return subset(*s.blocks.collect(old,n))
    c,z=s.prefix(previous,n)
    combined={}
    for name,(plan,rec) in {**previous,**data}.items():
        if plan['founders']!=n:
            continue
        arms=tuple(v.check_plan(plan).values())
        work=rec['performance']['logical_world_ticks']
        combined[name]=arms,work
        if name in data:
            c.add(plan,rec)
            ordinary,exchange=arms
            z[exchange]=work-z[ordinary]
    solved,rank=t.q.reduce_system(combined)
    check(rank==9 and solved==z and min(z.values())>=0,'unidentified or inconsistent total')
    t.q.development(c,combined,z)
    return subset(c,z)


def cell(n,entrants,ordinary,exchange,both,delta,reading):
    check(0<=both<=min(ordinary,exchange) and ordinary+exchange-both<=entrants<=n,
          'impossible fates')
    gains,losses=exchange-both,ordinary-both
    diff=t.q.duration.contrast(delta,entrants,exchange,ordinary,(gains,losses),n)
    return dict(entered=entrants,both=both,neither=entrants-ordinary-exchange+both,
                exchange_only=gains,ordinary_only=losses,
                exchange_net=gains-losses,exchange_ticks=delta,reading_ticks=reading,
                paired_death_bounds=diff['joint_failure_ticks_bounds'],
                per_start=delta/n,above_five=reading>5*abs(delta),
                opposite_directions=(gains-losses)*delta<0)


def details(c,z):
    t.q.development(c,{},z)
    out={}
    for name in GROWTH:
        o,x,a=k[name],k['X'+name],k['L'+name]
        joint=c.intersection(o,x)
        check(joint is not None and c.pair(o,a) is not None,'pair loss')
        out[name]=cell(c.size,c.entry[o[0]],c.alive[o],c.alive[x],joint,z[x]-z[o],z[o]-z[a])
    return out


def report(exports=None,partial=False):
    old,previous,data=verify(exports)
    cuts=CUTS[:2] if partial else CUTS
    quarters={}
    last=None
    for n in cuts:
        c,z=cut(n,old,previous,data)
        if last:
            a,b=last
            quarters[n]=details(c.net(a),{q:z[q]-b[q] for q in z})
        else:
            quarters[n]=details(c,z)
        last=c,z
    total=details(*last)
    for mode in GROWTH:
        for key in ('entered','both','neither','exchange_only','ordinary_only',
                    'exchange_net','exchange_ticks','reading_ticks'):
            check(sum(rows[mode][key] for rows in quarters.values())==total[mode][key],
                  'nested accounting')
    def across(name):
        events=[rows[name] for rows in quarters.values()]
        return dict(both_signs=all(any(r['exchange_ticks']*sign>0 for r in events)
                                   for sign in (-1,1)),
                    two_way=any(min(r['exchange_only'],r['ordinary_only'])>0 for r in events),
                    large_reading=sum(r['above_five'] for r in events))
    return dict(usage=s.session.count(list(data.values())),quarters=quarters,total=total,
                tests={m:across(m) for m in GROWTH})


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('--exports',type=Path)
    cli.add_argument('--partial',action='store_true')
    a=cli.parse_args()
    print(json.dumps(report(a.exports,a.partial),sort_keys=True,indent=2))
