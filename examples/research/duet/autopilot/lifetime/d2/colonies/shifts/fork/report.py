"""Account for every assignment, keeping replays nested inside their source pool."""
from argparse import ArgumentParser
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import stdev
from .play import inspect, a, g, RATES, MEASURES, read_block, check
from ..census import paired


def build(records,folder):
    raw=sha256()
    rows=[]
    for (idx,arm),anchor in sorted(records.items()):
        data=(folder/f'{idx}_{arm}.txt').read_bytes()
        raw.update(data)
        values=read_block(data,idx,arm)
        i,b,tick,actor,slot,first,alt=map(int,anchor.split()[:7])
        check((i,b)==(idx,arm),'assignment mismatch')
        for q in RATES:
            row=dict(pool=idx,arm=arm,tick=tick,actor=actor,slot=slot,
                     first=first,alt=alt,q=q)
            for k,mode in enumerate(('intact','old')):
                for measure in MEASURES:
                    row[f'{mode}_{measure}']=sum(values[t,q][k][measure] for t in range(32))
            rows.append(row)
    return rows,raw.hexdigest()


def contrast(values):
    totals=sum(values)
    signs=paired(sum(n>0 for n in values),sum(n<0 for n in values),len(values))
    return dict(total=totals,mean=totals/(len(values)*32),assigned=totals/(1024*32),
                se_across_pools=stdev(values)/(32*len(values)**0.5),**signs)


def result(rows,anchors_sha256,replay_sha256):
    groups=defaultdict(list)
    for row in rows:
        k=row['arm'],row['q']
        check(k[0] in (1,2) and k[1] in RATES and
              g.START<=row['pool']<g.END,'unknown group')
        groups[k].append(row)
    out={}
    for arm in (1,2):
        assigned=[r['pool'] for r in groups[arm,1]]
        check(assigned==sorted(set(assigned)) and len(assigned)>1,'repeat assignment')
        lost=sum(r['slot']==-1 for r in groups[arm,1])
        reports={}
        births={}
        for q in RATES:
            batch=groups[arm,q]
            check([r['pool'] for r in batch]==assigned,'missing pair')
            for r,origin in zip(batch,groups[arm,1]):
                check(all(r[k]==origin[k] for k in ('tick','actor','slot','first','alt')),
                      'inconsistent selection')
                if r['slot']==-1:
                    check(r['intact_displaced']==r['old_displaced']==32 and
                          not r['intact_turns'] and not r['old_turns'],'immediate loss')
                for m in ('intact_','old_'):
                    check(r[m+'death']+r[m+'displaced']+r[m+'alive']==32,'focal balance')
                check(r['intact_returned']==r['old_returned']==r['intact_right']+r['old_right'],
                      'return comparison')
            both={}
            for key in MEASURES:
                left=[r['intact_'+key] for r in batch]
                right=[r['old_'+key] for r in batch]
                delta=[x-y for x,y in zip(left,right)]
                both[key]=dict(intact=sum(left),old=sum(right),effect=contrast(delta))
                if key=='births':
                    births[q]=delta
            reports[str(q)]=both
        primary=reports['1']['births']['effect']
        out[str(arm)]=dict(assigned=1024,eligible=len(assigned),missing=1024-len(assigned),
                           same_tick_loss=lost,paired_tapes_per_rate=32*len(assigned),
                           passed=primary['total']>0 and primary['wins']>primary['losses']
                           and primary['p']<0.025,
                           slow_less_fair=contrast([x-y for x,y in zip(births[1],births[8])]),
                           rates=reports)
    return dict(anchors_sha256=anchors_sha256,replay_sha256=replay_sha256,
                verified_rows=(g.END-g.START)*6,arms=out)


def save(rows,path):
    with path.open('x') as out:
        writer=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def saved(path):
    with path.open() as stream:
        return [{k:int(v) for k,v in row.items()} for row in csv.DictReader(stream)]


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('capture',type=Path)
    p.add_argument('folder',type=Path)
    p.add_argument('--save',type=Path)
    x=p.parse_args()
    anchors,fingerprint=inspect(x.capture,wild=a.saved())
    rows,raw=build(anchors,x.folder)
    report=result(rows,fingerprint,raw)
    if x.save:
        save(rows,x.save)
    print(json.dumps(report,indent=2))
