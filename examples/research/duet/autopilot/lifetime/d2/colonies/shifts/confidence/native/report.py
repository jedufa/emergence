"""Verify the scientific projections without contacting the workstation."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from .. import report as r

check = r.ledger.check
HERE = Path(__file__).resolve().parent
REV = '56cc2ef3d9329c1909ce6cdc6c774c14e3004bc1'
ENGINE = 'efd658de1947820c2069694b69e1ac4704cef5d2904e4967e63e2ae146d42d42'
TAGS = ('on2','on4','off8','off4','off2','new8')
SPACING = ('even','uneven')
MORE = ('new2','new4')
DURATION = ('at256','at512','at1024')
PROBE = ('paircpu','paircuda')
ARMS = ['active','masked','inactive','uninformative','adaptive','baseline']


def params(tag):
    small = tag in PROBE
    backend = 'cpu' if tag=='paircpu' else 'cuda'
    field = 16090929 if tag.startswith('new') else 15090929
    n = 4 if small else 64
    ticks = 128 if small else int(tag[2:]) if tag in DURATION else 2048
    states = next((int(p[-1]) for p in TAGS+MORE if tag.startswith(p)),8)
    return dict(schema_version='EIEL_DUET_D2_REQUEST_V1',backend=backend,world_size=32,
                states=states,cost=0,d4=not tag.startswith('off'),
                gap_ticks=[1,2,5] if small else [1,5,1,5] if tag.endswith('uneven') else [3]*4,
                origins=list(range(field+1,field+n+1)),field=field,total_ticks=ticks,
                checkpoint_ticks=[ticks//2], arms=['active','inactive','masked','uninformative']
                if small else ARMS,batch_size=16,dispatch_ticks=32,workers=1,trace=small,
                wall_seconds=240)


def receipt(tag, record, exports=None, *, design=params, revision=REV, engine=ENGINE):
    s = record['summary']
    p = record['proposal']
    d = s['d2']
    x = p['parameters']
    n = len(x['origins'])
    total = n*len(x['arms'])
    ticks = total*x['total_ticks']
    check(x==design(tag) and p['template']=='duet.d2.'+x['backend']+'.v1'
          and d['backend']==x['backend'],'design')
    check(p['source_revision']==s['source_revision']==revision
          and p['engine_sha256']==s['analysis_sha256']==engine,'source')
    for section in (record,s,d):
        for k,v in section.items():
            if k.endswith('_sha256'):
                check(bool(re.fullmatch('[a-f0-9]{64}',v)),k)
    check(s['assigned_rows']==s['committed_rows']==total and s['observed_founders']==n
          and not s['missing_rows'] and not s['contradictions'] and not s['truncated']
          and s['audit_state']=='verified_complete','incomplete')
    check(d['logical_world_ticks']==p['budget']['max_logical_world_ticks']==ticks
          and 0<d['physical_world_ticks']<=ticks and 0<record['elapsed']<=p['budget']['max_elapsed_seconds'],
          'work')
    check([a['arm_id'] for a in s['arms']]==x['arms'],'arms')
    alive = {}
    for a in s['arms']:
        check(a['assigned_rows']==a['challenge_entrants']==a['observed_rows']==n
              and a['missing_rows']==a['early_extinctions']==0 and 0<=a['survived_challenge']<=n,
              'arm counts')
        alive[a['arm_id']] = a['survived_challenge']
    check(sum(alive.values())+d['extinctions']==total,'fates')
    contrasts = {}
    for c in s['contrasts']:
        j = c['treatment_arm']
        u,v = c['positive_pairs'],c['negative_pairs']
        check(j not in contrasts and c['control_arm']=='masked' and
              c['complete_pairs']==c['planned_pairs']==n and c['excluded_pairs']==0
              and c['informative_pairs']==u+v==n-c['tied_pairs']
              and 0<=u<=alive[j] and 0<=v<=n-alive[j]
              and u-v==alive[j]-alive['masked'] and c['effect']==(u-v)/n,'contrast')
        contrasts[j] = [u,v]
    check(set(contrasts)==set(alive)-{'masked'},'all contrasts')
    if exports is not None:
        raw = (exports/(tag+'.summary')).read_bytes()
        check(sha256(raw).hexdigest()==record['export_sha256'] and len(raw)==record['bytes'],'bytes')
        old = json.loads(raw)
        for k in ('snapshot_id','job_id','artifact_ids'):
            del old[k]
        del old['d2']['campaign_id']
        check(old==s,'export')
    return dict(alive=alive,active_only=contrasts['active'][0],masked_only=contrasts['active'][1],
                margin=alive['active']-alive['masked'],active_minus_uninformative=alive['active']-alive['uninformative'])


def report(exports=None, pilot=False):
    names = (*PROBE,*SPACING)
    if not pilot:
        names += tuple(k+s for k in TAGS+MORE for s in SPACING) + DURATION
    data = {k:json.loads((HERE/'data'/(k+'.json')).read_bytes()) for k in names}
    rows = {k:receipt(k,v,exports) for k,v in data.items()}
    for key in ('export_sha256','native_receipt_sha256'):
        check(len({(v if key=='export_sha256' else v['summary'])[key] for v in data.values()})==len(names),
              'duplicate')
    cpu,gpu = [data[k]['summary'] for k in PROBE]
    science = ('semantic_sha256','checkpoints_sha256','outcomes_sha256','source_sha256',
               'births','deaths','extinctions','logical_world_ticks','physical_world_ticks')
    check(all(cpu['d2'][k]==gpu['d2'][k] for k in science) and cpu['arms']==gpu['arms']
          and cpu['contrasts']==gpu['contrasts'],'backend comparison')
    out = dict(parity_fields=science,panels=rows,
               discordant=any(rows[k]['active_only']+rows[k]['masked_only'] for k in SPACING),
               even_minus_uneven=rows['even']['margin']-rows['uneven']['margin'])
    for backend in ('cpu','cuda'):
        records=[v for v in data.values() if v['summary']['d2']['backend']==backend]
        out[backend]=dict(panels=len(records),assigned=sum(v['summary']['assigned_rows'] for v in records),
                          elapsed=sum(v['elapsed'] for v in records),
                          failed_attempts=sum(v['attempts_failed'] for v in records),
                          physical=sum(v['summary']['d2']['physical_world_ticks'] for v in records),
                          logical=sum(v['summary']['d2']['logical_world_ticks'] for v in records))
    if not pilot:
        out['negative_in_cross']=sum(rows[t+s]['margin']<0 for t in TAGS[:-1] for s in SPACING)
        out['negative_new_field']=sum(rows['new8'+s]['margin']<0 for s in SPACING)
        check(set(data)=={p.stem for p in (HERE/'data').glob('*.json')},'panel ledger')
        out['descending']={s:rows['new2'+s]['alive']['active']>rows['new4'+s]['alive']['active']>
                             rows['new8'+s]['alive']['active'] for s in SPACING}
        out['by_1024']=rows['at1024']['margin']<0
    return out


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--exports',type=Path)
    cli.add_argument('--pilot',action='store_true')
    cli.add_argument('--write',action='store_true')
    args=cli.parse_args()
    out = report(args.exports,args.pilot)
    if not args.pilot:
        r.save(HERE/'results.json',out,args.write)
    print(out['cpu'],out['cuda'])
