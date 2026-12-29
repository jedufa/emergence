"""Analyze every uniform endpoint and the separate census of paired-probe candidates."""
from argparse import ArgumentParser
import json
from hashlib import sha256
from pathlib import Path
from . import score as s
from .. import census as c


def label(g,active):
    return str(int(bool(active)))+'-'+format(g,'x')


def collect(rows,tagged):
    tables={}
    groups={}
    for (i,q,e,t),r in sorted(rows.items()):
        if t!=65536 or (tagged and (q!=1 or e==3)):
            continue
        grp=groups.setdefault(f'{q}_{e}',{})
        draw=r['draw']
        hits=[g for g in r['hist'] if c.stage(g,bool(e))==3]
        if draw is not None:
            for g in [draw,*hits]:
                tables[label(g,e)]=s.r.evolved(g,bool(e))
        grp[i]=(label(draw,e) if draw is not None else None,[label(g,e) for g in hits])
    return tables,groups


def encode(data):
    return (json.dumps(data,sort_keys=True,separators=(',',':'))+'\n').encode()


def summarize(counts,controls,groups):
    wins=s.winners(counts,controls)
    result={}
    for name,group in groups.items():
        draws={i:g for i,(g,h) in group.items() if g is not None}
        chosen={i:g for i,g in draws.items() if g in wins}
        both=[i for i,g in chosen.items() if g in group[i][1]]
        row=result[name]=dict(assigned=len(group),occupied=len(draws),
            qualified=chosen,both=both,qualified_in_paired_census=[
                i for i,(g,h) in group.items() if any(x in wins for x in h)])
        for schedule in s.t.SCHEDULES:
            r=counts[schedule]
            rivals=controls[schedule]
            row[schedule]=dict(
                whole=s.sum_scores(draws.values(),r),hits=s.sum_scores(chosen.values(),r),
                same_as_update=sum(any(r[g]['full']==rivals['update'+str(j)] for j in range(4))
                                   for g in chosen.values()),
                beat_adaptive_net=sum(r[g]['full']['net']>max(c['net'] for k,c in rivals.items()
                                      if k.startswith(s.ADAPT)) for g in chosen.values()),
                passed_here=sum(s.gates(r[g],rivals)['passed'] for g in draws.values()))
    return result


def run(rows,seed,tagged,save=None):
    tables,groups=collect(rows,tagged)
    counts,controls,hashes=s.panel(tables,seed)
    data=encode(counts)
    report=dict(types=len(tables),hashes=hashes,controls=controls,
                outcomes_sha256=sha256(data).hexdigest(),groups=summarize(counts,controls,groups))
    if save:
        with save.open('xb') as f:
            f.write(data)
    wins=s.winners(counts,controls)
    if wins:
        for condition in ('fixed','rapid'):
            sub,bases,h=s.panel({k:tables[k] for k in sorted(wins)},seed,condition)
            report[condition]=dict(hashes=h,controls=bases,
                types=len(wins),arms={k:s.sum_scores(sorted(wins),r) for k,r in sub.items()},
                outcomes_sha256=sha256(encode(sub)).hexdigest())
    return report


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('--save',type=Path)
    cli.add_argument('--confirmation',type=Path)
    args=cli.parse_args()
    if args.confirmation:
        from ..confirmation import generate as g
        rows,_=c.read(args.confirmation,range(g.START,g.END),g.CASES)
        result=run(rows,s.t.REPEAT,True,args.save)
    else:
        rows,_=c.read(c.HERE/'ledger')
        result=run(rows,s.t.TRAIN,False,args.save)
    print(json.dumps(result,sort_keys=True,indent=2))
