"""Cross-check a completed set of blocks with independent builds and a second frame census."""
import argparse
from pathlib import Path
import math
import re

from . import alternating, causal
from .. import audit, campaign, paired, run as r


def check_counts(folder,block,record):
    r.require({k:v for k,v in record.items() if k!='counts'}==alternating.inputs(folder,block),
              'second census parent')
    counts=record['counts']
    r.require(counts['founders']==128,'census size')
    entries=audit.rows(folder/'circuits.csv')
    for arm in paired.ARMS:
        sample=counts['arms'][arm]
        for phase in alternating.PHASES:
            rows=[x for x in entries if x['arm']==arm and x['phase']==phase]
            z=sample[phase]
            r.require(len(rows)==128 and audit.bits(rows,'alive')==z['occupied']
                      and all(z[k]==sum(int(x[k]) for x in rows) for k in ('nonempty','alive','wide'))
                      and 0<=z['overlap']<=min(z['wide'],z['any']) and
                      max(z['same_motor_pair'],z['positive_pair'])<=z['pair']<=z['any']<=z['nonempty']
                      and z['any']+z['pair']<=z['rows']<=6*z['any'],'census populations')
            for k in alternating.SCREENS:
                r.require(0<=z['all_carriers'][k]<=z['carrier_worlds'][k]<=min(z['occupied'],z[k]),
                          'census carriers')
        for k in alternating.SCREENS:
            q=sample['changes'][k]
            grid=q['entry_to_normal']
            r.require(sum(map(sum,(x.values() for x in grid.values())))==128
                      and sum(grid['present'].values())==sample['entry']['carrier_worlds'][k]
                      and sum(x['present'] for x in grid.values())==sample['normal']['carrier_worlds'][k]
                      and sum(q['survivor_share'].values())==sample['normal']['occupied']
                      and grid['empty']['empty']==128-sample['entry']['occupied'],
                      'census transitions')
    return counts


def verify(root,records,blocks):
    """The selected replays include all positive blocks plus the first block."""
    r.require(set(records)==set(blocks) and tuple(blocks)==campaign.BLOCKS[:len(blocks)],'receipt coverage')
    histories=[]
    evidence={}
    models=set()
    timing=[]
    repeated=[]
    for block in blocks:
        folder=root/block
        row=records[block]
        model=r.assist.load(folder/'model.json')
        # Historical builds include their temporary compile paths. A binary
        # identity pins one run. Compare source inputs across runners.
        models.add(tuple(model[k] for k in ('sources','reserved','compiler'))+
                   (campaign.digest(model['inputs']),))
        histories.append(check_counts(folder,block,row['census']))
        cost=row['run']
        r.require(cost['code']==0 and all(math.isfinite(cost[k]) and cost[k]>0 for k in
                  ('seconds','user','maxrss_kib')) and math.isfinite(cost['sys']) and cost['sys']>=0,
                  'timing receipt')
        timing.append(cost)
        replay=row['secondary_build']
        hits={k:r.assist.load(folder/k/'audit.json')['hits'] for k in causal.FLAGS}
        required=block==blocks[0] or any(hits.values())
        r.require(set(replay)==(set(causal.FLAGS) if required else set()),'verification subset')
        for k,alt in replay.items():
            src=r.assist.load(folder/k/'receipt.json')
            required_keys=set(src)-{'mode','elapsed','binary','sources'}
            r.require(src['mode']=='main' and alt['mode']=='alt' and set(alt)==set(src)
                      and all(src[j]==alt[j] for j in required_keys)
                      and src['binary']!=alt['binary'] and all(re.fullmatch('[a-f0-9]{64}',alt[j])
                      for j in ('sources','binary')) and alt['elapsed']>0,'secondary build')
        if required:
            repeated.append(block)
        report=r.assist.load(folder/'paired.json')
        nominations={str(x['seed']):x['reasons'] for x in report['followup']}
        counts=audit.rows(folder/'circuits.csv')
        for x in audit.rows(folder/'results.csv'):
            if x['arm']!=paired.MOVING or not int(x['active']):
                continue
            s=x['seed']
            points={q['phase']:int(q['narrow']) for q in counts if q['seed']==s and q['arm']==paired.MOVING}
            evidence[s]=dict(block=block,strict=[k for k in hits if s in hits[k]],
                             carriers=points,reasons=nominations.get(s,[]),
                             immediate=int(x['immediate_gain'])-int(x['immediate_loss']),
                             lag3=int(x['favors'])-int(x['avoids']))
    r.require(len(models)==1,'mixed primary sources or reservation ledgers')
    return dict(replayed=repeated,survivors=evidence,counts=alternating.combine(histories),
                launch_seconds=round(sum(x['seconds'] for x in timing),3),
                cpu_seconds=round(sum(x['user']+x['sys'] for x in timing),3),
                largest_child_rss_kib=max(x['maxrss_kib'] for x in timing))


def collect(work,root,blocks):
    docs={}
    for b in blocks:
        replays=work/'causal-confirmed'/b
        docs[b]=dict(census=r.assist.load(work/'alternating'/(b+'.json')),
                     run=r.assist.load(work/'times'/(b+'.timing')),
                     secondary_build={x.stem:r.assist.load(x) for x in replays.glob('*.json')})
    return dict(blocks=docs,summary=verify(root,docs,blocks))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('work',type=Path)
    cli.add_argument('ledgers',type=Path)
    cli.add_argument('output',type=Path)
    args=cli.parse_args()
    r.require(not args.output.resolve().is_relative_to(r.REPO),'external only')
    r.emit(args.output,collect(args.work,args.ledgers,campaign.BLOCKS))
