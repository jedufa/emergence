"""Reapply the matched parent intervention to the first eight expansion blocks."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import time

from . import audit, campaign, parents as p, run as r
from .expansion import ledger

BLOCKS=campaign.BLOCKS[:8]
PLAN=r.HERE/'early_births.md'


def inputs(root,b):
    r.require(b in BLOCKS,'wrong half of the study')
    folder=root/b
    circuits=ledger.check(folder,b)
    index={x['seed']:int(x['narrow']) for x in circuits
           if x['phase']=='entry' and x['arm']=='rotating_scattered'}
    entries=[(i,x,index[x['seed']]) for i,x in enumerate(audit.rows(folder/'results.csv'))
             if x['arm']=='rotating_scattered' and int(x['entry_active'])]
    r.require(len(index)==128 and all(int(x['entry_active'])>=16 for _,x,_ in entries),
              'sample coverage')
    source={name:r.digest(folder/name) for name in ('results.csv','model.json','circuits.csv')}
    return entries,dict(parent=source,plan=r.digest(PLAN),driver=r.digest(Path(__file__)),
                        protocol=p.protocol(),block=b)


def run(root,work,b,study,jobs):
    r.require(not work.is_relative_to(r.REPO) and not study.is_relative_to(r.REPO),'external only')
    info=r.assist.load(work/'build.json')
    r.require(info['protocol']==p.protocol() and all(
        r.digest(work/m)==info[m]['binary'] and r.digest(work/(m+'.sources'))==info[m]['sources']
        for m in ('main','alt')),'rebuild in a new directory')
    rows,identity=inputs(root,b)
    model=r.assist.load(root/b/'model.json')
    key=tuple(bytes.fromhex(model[k]) for k in ('sources','binary'))
    dst=work/b
    (dst/'private').mkdir(parents=True)
    def single(item):
        i,x,_=item
        return p.one(work,b,x,study/'cases'/f'{i:06}'/'native',key)
    start=time.monotonic()
    out=[]
    h=sha256()
    with ThreadPoolExecutor(jobs) as pool:
        for i,(group,digest) in enumerate(pool.map(single,rows),1):
            out.extend(group)
            h.update(digest)
            print(b,i,len(rows),round(time.monotonic()-start,1),flush=True)
    r.table(dst/'communities.csv',out)
    r.emit(dst/'receipt.json',dict(inputs=identity,build=info,paired_tapes=h.hexdigest(),
                                   rows=r.digest(dst/'communities.csv')))
    check(root,work,b)


def check(root,work,b):
    entries,identity=inputs(root,b)
    rec=r.assist.load(work/b/'receipt.json')
    table=work/b/'communities.csv'
    builds=rec['build']
    r.require(rec['inputs']==identity and builds['protocol']==p.protocol() and
              builds['main']['binary']!=builds['alt']['binary'] and
              len(bytes.fromhex(rec['paired_tapes']))==32 and rec['rows']==r.digest(table),
              'paired trial provenance')
    data=iter(audit.rows(table))
    observations=[]
    for _,x,narrow in entries:
        status='survivor' if int(x['active']) else ('primary' if narrow else 'other_loss')
        private=None
        for risk in p.RISKS:
            for m in p.MODES:
                row=next(data)
                r.require(list(row)==p.KEYS+p.LIFE+p.EVENTS and [row[k] for k in p.KEYS[:-1]]==
                          [b,x['seed'],str(risk),m,'16'],'assigned sample')
                z={k:int(row[k]) for k in p.LIFE+p.EVENTS}
                p.physical(z,16)
                if private is None:
                    private=int(row['private'])
                r.require(int(row['private'])==private<=16 and
                          max(z['births_up']+z['births_down'],z['longer']+z['shorter'])
                          <=z['diverged']<=z['changed']<=z['exposed']<=private and
                          z['changed']<=z['altered']<=z['seen']<=min(z['ticks'],private*512)
                          and z['exposed']<=z['seen'],'intervention bounds')
                if m=='intact':
                    r.require(z['seen']==0,'altered control')
                    ref=z
                else:
                    diff=ref['children']-z['children']
                    r.require((z['diverged'] or all(z[k]==ref[k] for k in p.LIFE))
                              and (not diff or z['births_up' if diff>0 else 'births_down']),
                              'unexplained change')
                    observations.append((x['seed'],status,risk,ref,z))
    r.require(next(data,None) is None,'unassigned births')
    return observations


def verify(root,work):
    cases=[row for b in BLOCKS for row in check(root,work,b)]
    r.require(len(cases)==340 and len({s for s,*_ in cases})==170,'all entrants')
    result={}
    for risk in p.RISKS:
        for name in ('all','primary','survivor','other_loss'):
            rows=[(s,a,b) for s,status,pressure,a,b in cases
                  if pressure==risk and (name=='all' or status==name)]
            intact={s:a['children'] for s,a,_ in rows}
            latest={s:b['children'] for s,_,b in rows}
            primary=risk==384 and name=='primary'
            contrast=r.assist.contrast(intact,latest,1 if primary else None,False)
            contrast['sign_balance_pp']=contrast.pop('difference_pp')
            contrast.update(intact=sum(intact.values()),latest=sum(latest.values()),
                            divergent=sum(b['diverged'] for _,_,b in rows))
            result.setdefault(str(risk),{})[name]=contrast
    return dict(assigned=1024,entrants=170,subjects=2720,contrasts=result)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('work',type=Path)
    cli.add_argument('block',choices=BLOCKS)
    cli.add_argument('study',type=Path)
    cli.add_argument('--jobs',type=int,choices=range(1,10),default=2)
    a=cli.parse_args()
    run(a.root.resolve(),a.work.resolve(),a.block,a.study.resolve(),a.jobs)
