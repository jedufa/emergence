"""Reconcile audited ERG summaries against the predeclared schedules."""
from argparse import ArgumentParser
import json
from pathlib import Path
from ...native import report as old

HERE=Path(__file__).resolve().parent
REV='e1caaa8c8b3818e20ad9cb32cb107c5140695794'
ENGINE='e23696e61657792f94711fbb5438957163f390cd32a12373e6c6a4a412034265'
PILOT=('pcpu','pcuda')
PATTERNS=('3333','1515','5151','1155','5511')
GROUPS=('a','b','x')
SAME=('semantic_sha256','checkpoints_sha256','outcomes_sha256','source_sha256',
      'births','deaths','mutations','extinctions','logical_world_ticks','physical_world_ticks')
check=old.check


def params(tag):
    pilot=tag in PILOT
    field=18090929 if tag[0]=='b' else 17090929
    ticks=128 if pilot else 2048
    n=4 if pilot else 64
    return dict(schema_version='EIEL_DUET_D2_REQUEST_V1',backend='cpu' if tag=='pcpu' else 'cuda',
                world_size=32,states=8,cost=0,d4=tag[0]!='x',
                gap_ticks=list(map(int,'1155' if pilot else tag[1:])),
                origins=list(range(field+1,field+1+n)),field=field,total_ticks=ticks,
                checkpoint_ticks=[ticks//2],arms=old.ARMS[:4] if pilot else old.ARMS,
                batch_size=16,dispatch_ticks=32,workers=1,trace=pilot,wall_seconds=240)


def report(exports=None, groups=GROUPS):
    tags=[*PILOT,*(letter+g for letter in groups for g in PATTERNS)]
    data={t:json.loads((HERE/'data'/(t+'.json')).read_bytes()) for t in tags}
    rows={t:old.receipt(t,x,exports,design=params,revision=REV,engine=ENGINE)
          for t,x in data.items()}
    for key in ('export_sha256','native_receipt_sha256'):
        check(len({(v if key=='export_sha256' else v['summary'])[key] for v in data.values()})
              ==len(tags),'duplicate summary')
    cpu,gpu=[data[k]['summary'] for k in PILOT]
    check(all(cpu['d2'][k]==gpu['d2'][k] for k in SAME) and
          cpu['arms']==gpu['arms'] and cpu['contrasts']==gpu['contrasts'],'parity')
    out=dict(panels=rows,parity_fields=SAME)
    for backend in ('cpu','cuda'):
        records=[v for v in data.values() if v['summary']['d2']['backend']==backend]
        out[backend]=dict(jobs=len(records),seconds=sum(v['elapsed'] for v in records),
                          attempts_failed=sum(v['attempts_failed'] for v in records),
                          rows=sum(v['summary']['committed_rows'] for v in records),
                          physical=sum(v['summary']['d2']['physical_world_ticks'] for v in records),
                          logical=sum(v['summary']['d2']['logical_world_ticks'] for v in records))
    if groups==GROUPS:
        check(set(tags)=={p.stem for p in (HERE/'data').glob('*.json')},'coverage')
        alive={k:v['alive'] for k,v in rows.items()}
        out['deficit']=all(alive[k+p][arm]<alive[k+p]['masked']
                           for k in 'ab' for p in PATTERNS[-2:] for arm in ('active','uninformative'))
        out['invariant']={arm:len({alive['x'+p][arm] for p in PATTERNS})==1
                          for arm in ('inactive','baseline')}
        out['phase_range']={k:{arm:max(alive[k+p][arm] for p in PATTERNS)-
                                     min(alive[k+p][arm] for p in PATTERNS)
                               for arm in old.ARMS} for k in GROUPS}
    return out


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--exports',type=Path)
    p.add_argument('--write',action='store_true')
    args=p.parse_args()
    res=report(args.exports)
    old.r.save(HERE/'results.json',res,args.write)
    print(res['cpu'],res['cuda'],res['deficit'],res['invariant'])
