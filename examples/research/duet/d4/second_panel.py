"""Chronological transfer check on all entrants in the second half of the expansion."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from statistics import median
import time
import zlib

from . import audit, campaign, functional, predictability as p, run as r

BLOCKS=campaign.BLOCKS[8:]
DESIGN=r.HERE/'second_panel.md'
EXAMPLE='1175623137'


def protocol():
    return {f:r.digest(r.HERE/f) for f in ('second_panel.md','second_panel.py','predictability.cpp',
                                            'predictability.md','predictability.py','portability.py')}


def entrants(folder,b):
    src,rows=functional.inputs(folder,b)
    keep=[x for x in rows if int(x['entry_active'])]
    r.require(b in BLOCKS and len(rows)==128 and all(int(x['entry_active'])>=16 for x in keep),
              'insufficient founders or live donors')
    return r.digest(src),keep


def build(work):
    r.require(not work.is_relative_to(r.REPO),'external only')
    work.mkdir(parents=True)
    info={}
    for mode in ('main','alt'):
        exe=r.build(work,mode,'predictability.cpp')
        info[mode]=dict(sources=r.digest(exe.with_suffix('.sources')),binary=r.digest(exe))
    r.emit(work/'build.json',dict(info,protocol=protocol()))


def run(root,work,b,study,jobs):
    r.require(not work.is_relative_to(r.REPO) and not study.is_relative_to(r.REPO),'external only')
    info=r.assist.load(work/'build.json')
    r.require(info['protocol']==protocol() and all(
        r.digest(work/m)==info[m]['binary'] and r.digest(work/(m+'.sources'))==info[m]['sources']
        for m in ('main','alt')),'rebuild in a new directory')
    source,keep=entrants(root/b,b)
    index={x['seed']:i for i,x in enumerate(audit.rows(root/b/'results.csv'))
           if x['arm']=='rotating_scattered'}
    dst=work/b
    private=dst/'private'
    private.mkdir(parents=True)
    def one(x):
        frames=study/'cases'/f"{index[x['seed']]:06}"/'native'
        tape=private/x['seed']
        rows=p.one(work/'main',b,x,frames,tape)
        r.require(not p.one(work/'alt',b,x,frames,tape),'missing primary')
        raw=tape.read_bytes()
        packed=tape.with_suffix('.zlib')
        with packed.open('xb') as f:
            f.write(zlib.compress(raw,3))
        r.require(zlib.decompress(packed.read_bytes())==raw,'packed trace')
        tape.unlink()
        return rows,sha256(raw).digest()
    t0=time.monotonic()
    rows=[]
    h=sha256()
    with ThreadPoolExecutor(jobs) as pool:
        for i,(data,digest) in enumerate(pool.map(one,keep),1):
            rows.extend(data)
            h.update(digest)
            print(b,i,len(keep),round(time.monotonic()-t0,1),flush=True)
    if rows:
        r.table(dst/'populations.csv',rows)
    rec=dict(build=info,parent=source,block=b,entrants=len(keep),paired_tapes=h.hexdigest(),
             populations=r.digest(dst/'populations.csv') if rows else None)
    r.emit(dst/'receipt.json',rec)
    r.emit(dst/'audit.json',check(root,dst,b))


def check(root,folder,b):
    parent,keep=entrants(root/b,b)
    rec=r.assist.load(folder/'receipt.json')
    info=rec['build']
    file=folder/'populations.csv'
    r.require(rec['parent']==parent and rec['block']==b and rec['entrants']==len(keep) and
              rec['populations']==(r.digest(file) if keep else None) and file.is_file()==bool(keep)
              and info['protocol']==protocol() and info['main']['binary']!=info['alt']['binary']
              and len(bytes.fromhex(rec['paired_tapes']))==32,'transfer provenance')
    data=iter(audit.rows(file) if keep else [])
    panel={}
    totals={clock:{mode:Counter() for mode in p.READINGS} for clock in p.CLOCKS}
    for x in keep:
        seed=x['seed']
        scores={clock:Counter() for clock in p.CLOCKS}
        for m in (0,1):
            for clock,(bad,equal,_) in zip(p.CLOCKS,p.fields(x,m),strict=True):
                for mode in p.READINGS:
                    row=next(data)
                    r.require(list(row)==p.KEYS+p.COUNTS+p.DIFF and [row[k] for k in p.KEYS]==
                        [b,seed,str(m),clock,mode,str(bad),str(equal),'64'],'transfer assignment')
                    z={k:int(row[k]) for k in p.COUNTS+p.DIFF}
                    t,n=z['ticks'],z['alive']
                    r.require(all(v>=0 for k,v in z.items() if k!='energy') and n<=64
                              and 192*n+64-n<=t<=192*64 and z['good']+z['bad']<=z['gathers']
                              and z['gathers']+z['moves']+z['attacks']<=t
                              and max(z['paid'],z['risk'],z['altered'],z['eligible'])<=t
                              and z['favor']+z['avoid']<=z['switched']<=z['eligible']
                              and z['good']<=z['earned']<=7*z['good']
                              and z['bad']<=z['lost']<=7*z['bad']
                              and 2*z['moves']<=z['travel']<=6*z['moves']
                              and z['energy']==64*30+z['earned']-z['lost']-z['gathers']
                                  -z['travel']-z['attacks']-z['paid']
                              and z['living']>=n and (n or not z['living'])
                              and (mode in ('intact','opposite') or not z['eligible']), 'physical rows')
                    if mode=='intact':
                        ref=z
                        r.require(not z['diverged'] and not z['altered'],'intact reference')
                    if mode=='latest':
                        for k in ('alive','living'):
                            scores[clock][k]+=ref[k]-z[k]
                    r.require(ref['alive']-n==z['alive_up']-z['alive_down'] and
                              max(z['alive_up']+z['alive_down'],z['living_up']+z['living_down'])
                              <=z['diverged']<=64 and z['diverged']<=z['altered'] and
                              (z['diverged'] or ref['living']==z['living']), 'paired outcomes')
                    totals[clock][mode].update(z)
        panel[seed]=scores
    r.require(next(data,None) is None,'unassigned transfers')
    return dict(panel=panel,totals=totals)


def summarize(panel,totals):
    def contrast(values,adjust):
        v=list(values.values())
        result=r.assist.contrast(values,dict.fromkeys(values,0),2 if adjust else None,False)
        result['sign_balance_pp']=result.pop('difference_pp')
        result.update(median=median(v),mean=round(sum(v)/len(v),6),total=sum(v))
        return result
    a,b=p.CLOCKS
    out={}
    for k in ('living','alive'):
        grouped={s:x[a][k] for s,x in panel.items()}
        fast={s:x[b][k] for s,x in panel.items()}
        diff={s:grouped[s]-fast[s] for s in panel}
        out[k]=dict(grouped=contrast(grouped,k=='living'),interleaved=contrast(fast,False),
                    difference=contrast(diff,k=='living'))
    both=[s for s,x in panel.items() if all(x[a][k]>max(0,x[b][k]) for k in ('living','alive'))]
    return dict(assigned=128*len(BLOCKS),entrants=len(panel),trials=len(panel)*128*10,
                decisions=sum(y['ticks'] for c in totals.values() for y in c.values()),
                contrasts=out,all_four=both,example=panel[EXAMPLE],totals=totals)


def verify(root,folder):
    totals={clock:{mode:Counter() for mode in p.READINGS} for clock in p.CLOCKS}
    panel={}
    for b in BLOCKS:
        result=check(root,folder/b,b)
        r.require(result==r.assist.load(folder/b/'audit.json') and
                  panel.keys().isdisjoint(result['panel']),'transfer block')
        panel.update(result['panel'])
        for clock,group in result['totals'].items():
            for mode,y in group.items():
                totals[clock][mode].update(y)
    return summarize(panel,totals)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cmd=cli.add_subparsers(dest='operation',required=True)
    compile_cmd=cmd.add_parser('build')
    compile_cmd.add_argument('work',type=Path)
    batch=cmd.add_parser('run')
    batch.add_argument('ledgers',type=Path)
    batch.add_argument('work',type=Path)
    batch.add_argument('block',choices=BLOCKS)
    batch.add_argument('study',type=Path)
    batch.add_argument('--jobs',type=int,choices=range(1,10),default=2)
    a=cli.parse_args()
    if a.operation=='build':
        build(a.work.resolve())
    else:
        run(a.ledgers.resolve(),a.work.resolve(),a.block,a.study.resolve(),a.jobs)
