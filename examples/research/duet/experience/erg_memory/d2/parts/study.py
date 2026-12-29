"""Cancel the repeated GPU arm, then bound disjoint paired-failure contributions."""
import argparse
import json
from pathlib import Path
from . import design as d
from .. import study as main
from ..pilot import study as pilot

v,check=d.v,d.v.require


def prefix(data,n):
    a,b=[data[f'part{n}_{kind}'][1] for kind in ('intact','replace')]
    u,w=(r['summary']['arms'] for r in (a,b))
    check(u[0]==w[0],'blank anchor disagreement')
    left,right=u[1],w[1]
    k='challenge_entrants'
    check(left[k]==right[k] and not right['survived_challenge'],'inconsistent nested margins')
    key='logical_world_ticks'
    return n,left[k],left['survived_challenge'],a['performance'][key]-b['performance'][key]


def intervals(cuts):
    parts=[]
    for before,after in zip(cuts,cuts[1:]):
        n,entry,alive,gain=(q-p for p,q in zip(before,after,strict=True))
        check(n>0 and 0<=alive<=entry<=n,'prefix drift')
        result=main.t.q.duration.contrast(gain,entry,alive,0,(alive,0),n)
        parts.append(dict(first=before[0]+1,last=after[0],entered=entry,
                          paired_failures=entry-alive,**result))
    return parts


def report(exports=None):
    old,previous,panels=main.verify()
    anchors=pilot.report()
    check(anchors==v.read(pilot.d.HERE/'supplement.json'),'prior result')
    data=v.verify(d.HERE)
    plans=d.plans()
    check(set(plans)==set(data),'not all panels completed')
    for key,p in plans.items():
        check(p==data[key][0] and data[key][1]['source_revision']==d.SOURCE,'protocol')
    main.previous.joint({**old,**previous,**panels,**v.verify(pilot.d.HERE)},data,order=tuple(plans))
    if exports is not None:
        check(main.check_exports.check_all(exports,data)==len(plans),'exports')
    a,b=anchors['pilot'],anchors['remainder']
    start=(a['assigned'],a['entered'],a['left_only_survivors'],a['ticks'])
    stop=tuple(i+b[k] for i,k in zip(start,('assigned','entered','left_only_survivors','ticks'),strict=True))
    cuts=[start,*(prefix(data,n) for n in d.CUTS),stop]
    result=intervals(cuts)
    check(sum(r['paired_failures'] for r in result)==b['failures'],'paired failures')
    check(sum(r['ticks'] for r in result)==b['ticks'],'duration cancellation')
    return dict(blocks=result,positive_lower_count=sum(r['joint_failure_ticks_bounds'][0]>0
                for r in result),all_positive=all(r['ticks']>0 for r in result),
                usage=main.session.count(list(data.values())))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--exports',type=Path)
    print(json.dumps(report(cli.parse_args().exports),sort_keys=True,indent=2))
