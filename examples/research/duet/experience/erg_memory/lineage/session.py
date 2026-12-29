"""Recount the five full and sixteen prefix panels in this investigation."""
import argparse
import json
from pathlib import Path
import sys
if __package__:
    from .blocks import verify as v
else:
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
    from erg_memory.lineage.blocks import verify as v

t,check=v.t,v.check
HERE=Path(__file__).resolve().parent
FULL=('fresh_marks','wf_links','rf_links','wc_links','rc_links')
NAMES={8192:FULL,2048:tuple('partition2048_'+s for s in 'c f rc rf wc wf xb xc xf'.split()),
       792:tuple('partition792_'+s for s in 'rc rf wc wf xb xc xf'.split())}
STUDY=sum(NAMES.values(),())


def count(items):
    records=[r for p,r in items]
    check(records and all(r['state']=='completed' and r['audit_state']=='verified_complete'
          and r['rows']['committed_rows']==len(p['arms'])*p['founders']
          and p['max_batch_width']==128 for p,r in items),'incomplete or changed panel')
    check(len({r['engine_sha256'] for r in records})==1,'different engine')
    check(all(len({r[k] for r in records})==len(records)
              for k in ('export_sha256','native_plan_sha256','native_receipt_sha256')),'duplicate panel')
    def total(key):
        return sum(r['performance'][key] for r in records)
    actual=total('physical_world_ticks')
    logical=total('logical_world_ticks')
    active=total('active_batch_seconds')
    elapsed=total('elapsed_seconds')
    check(0<active<=elapsed and 0<actual<=logical,'work accounting')
    return dict(panels=len(items),assignments=sum(r['rows']['committed_rows'] for r in records),
                batches=sum(r['rows']['committed_batches'] for r in records),
                revisions=len({r['source_revision'] for r in records}),
                physical=actual,logical=logical,failed_attempts=total('failed_attempts'),
                active_seconds=round(active,4),reported_seconds=round(elapsed,4),
                physical_per_active_second=round(actual/active,1),
                physical_per_reported_second=round(actual/elapsed,1),
                physical_fraction=round(actual/logical,6))


def report(data,complete=True):
    check(len(set(STUDY))==len(STUDY)==21,'membership')
    t.interruption(data)
    for n in v.SIZES:
        v.design(data,n)
        check(set(v.proposals(n))==set(NAMES[n]),'prefix membership')
    done={k:data[k] for k in STUDY if k in data and data[k][1]['state']=='completed'}
    missing=sorted(set(STUDY)-done.keys())
    if complete:
        check(not missing,'unobserved research panels')
    for n,labels in NAMES.items():
        check(all(done[k][0]['founders']==n for k in labels if k in done),'wrong size')
    subsets={str(n):count([done[k] for k in labels if k in done]) for n,labels in NAMES.items()
             if set(labels)&done.keys()}
    totals=count(list(done.values()))
    if not missing:
        check(totals['assignments']==31*8192+43*2048+41*792,'assignment sum')
    return dict(missing=missing,by_schedule=subsets,total=totals,
                completions={k:r['updated_at'] for k,(p,r) in done.items()})


def audit(data):
    result=report(data)
    check(result==v.v.read(HERE/'session.json'),'session drift')
    original={k:pair for k,pair in data.items() if k in t.PRIMARY or pair[0]['founders']!=8192}
    early=t.recover(original)
    check(early==v.v.read(HERE/'duration.json'),'early work drift')
    current=t.recover(data)
    check(current==v.v.read(HERE/'expanded.json'),'paired work drift')
    check(early['arms']==current['arms'],'arm work drift')
    for key,before in early['within_growth'].items():
        after=current['within_growth'][key]
        lo,hi=before['joint_failure_ticks_bounds']
        left,right=after['joint_failure_ticks_bounds']
        check(before['ticks']==after['ticks'] and lo<=left<=right<=hi,'inconsistent refinement')
    check(v.k.report()==v.v.read(HERE/'comparisons.json'),'comparison drift')
    for n in v.SIZES:
        check(v.evaluate(data,n)==v.v.read(v.HERE/f'cut{n}.json'),'cut drift')
    if __package__:
        from .blocks import pilot, entry
    else:
        from erg_memory.lineage.blocks import pilot, entry
    check(entry.evaluate(data)==v.v.read(v.HERE/'entry.json'),'entry drift')
    check(pilot.evaluate(data)==v.v.read(v.HERE/'pilot.json'),'pilot drift')
    return result


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--progress',action='store_true')
    cli.add_argument('--audit',action='store_true')
    args=cli.parse_args()
    data=v.v.verify()
    result=audit(data) if args.audit else report(data,not args.progress)
    print(json.dumps(result,sort_keys=True,indent=2))
