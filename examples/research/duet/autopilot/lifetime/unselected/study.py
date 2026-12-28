"""Fresh unselected native recurrence persistence feasibility panel."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tempfile
import time

from examples.research.duet.autopilot.lifetime import persistence as p
from examples.research.duet.experience.duplication.delay.run import save
from tools.assist import research as assist

HERE=Path(__file__).resolve().parent
REPO=p.stress.driver.old.opening.REPO
META=('seed','ticks','decisions','births','end_active','sample_active','eligible','paid')
CAP=('agent','slot','age','site','width','actual','alternative','gain','oldest_first','prefix',
     'factual_hidden','altered_hidden','native_scores','first_strand','second_strand')


def seeds():
    spec=assist.load(HERE/'spec.json')
    assist.verify(HERE,spec)
    return list(assist.design(spec)[0])


def fingerprint(exe,mode):
    root=exe.parent/(mode+'-source')
    src=HERE.relative_to(REPO)/'sample.cpp'
    names=subprocess.check_output(['g++','-std=c++20','-DDUET_UNITS=2','-MM',src],
                                  cwd=root,text=True).replace('\\\n',' ').split()[1:]
    paths={(root/name).resolve().relative_to(root) for name in names}
    paths.update((HERE/name).relative_to(REPO) for name in
                 ('PLAN.md','spec.json','assignments.csv','manifest.json','study.py'))
    return ''.join(f'{sha256((root/name).read_bytes()).hexdigest()}  {name}\n'
                   for name in sorted(paths)).encode('ascii')


def emit(obj):
    return (json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()


def check(ok, label):
    if not ok:
        raise ValueError(label)


def audit(row,seed):
    check(set(row)==set(META)|{'capture','frame_sha256','prior_sha256'},'receipt schema')
    check(row['seed']==seed and 0<row['ticks']<=2383 and
          row['ticks']<=row['decisions']<=512*row['ticks'],'origin/tick accounting')
    check(0<=row['end_active']<=512 and 0<=row['eligible']<=row['sample_active']<=512
          and row['births']<=row['decisions'] and row['paid']<=row['decisions'],'census')
    check(bool(row['sample_active'])==(row['ticks']==2383),'sampling horizon')
    cap=row['capture']
    check(bool(cap)==bool(row['eligible']),'sample eligibility')
    if not cap:
        return
    check(set(cap)==set(CAP),'capture header')
    check(0<int(cap['agent'])<=256+row['births'] and 0<=int(cap['slot'])<512 and
          7<=int(cap['age'])<=128 and 0<=int(cap['site'])<1024,'capture identity')
    strands,n,prefix,h,base,gain=p.decode(cap)
    check(int(cap['width'])==n and len(prefix)==n and len(h)==7 and len(base)==7 and gain==96,
          'controller shape')
    check(all(-3<=v<=3 for strand in strands for v in strand),'allele bounds')
    check(all(abs(x)<=1023 for x in prefix),'prefix range')
    if not n:
        check(cap['actual']==cap['alternative']==str(base.index(max(base))),'empty circuit changed winner')
    else:
        # Exact factual capture and alternative validated by dense oracle.
        for seq in range(3):
            list(p.oracle(dict(cap,seed=str(seed)),seq))


def run(folder, mode, jobs):
    folder.mkdir(parents=True,exist_ok=True)
    keys=seeds()
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(jobs) as pool:
        exe=p.stress.driver.old.opening.build(Path(tmp),mode,HERE/'sample.cpp',customize=p.stress.customize)
        stamp=fingerprint(exe,mode)
        save(folder/(mode+'.sources'),stamp)
        work=folder/('work-'+mode+'-'+sha256(stamp).hexdigest())
        work.mkdir(exist_ok=True)
        def one(seed):
            dest=work/(str(seed)+'.json')
            if not dest.exists():
                with tempfile.TemporaryDirectory() as tmp:
                    frame=Path(tmp)/'frame'
                    out=subprocess.check_output([exe,frame],input=str(seed)+'\n',text=True)
                    lines=out.splitlines()
                    check(len(lines) in (1,2),'native rows')
                    row=dict(zip(META,map(int,lines[0].split(',')),strict=True))
                    cap=dict(zip(CAP,lines[1].split(','),strict=True)) if len(lines)==2 else None
                    entry=Path(str(frame)+'.entry')
                    row.update(capture=cap,frame_sha256=sha256(entry.read_bytes()).hexdigest(),
                               prior_sha256=sha256(Path(str(entry)+'.prior').read_bytes()).hexdigest())
                    check(entry.stat().st_size>=265472,'native frame')
                    audit(row,seed)
                    save(dest,emit(row))
            row=json.loads(dest.read_bytes())
            audit(row,seed)
            return row
        completed={}
        fs={pool.submit(one,k):k for k in keys}
        start=time.monotonic()
        try:
            for f in as_completed(fs):
                completed[fs[f]]=f.result()
                if len(completed)%32==0 or len(completed)==len(keys):
                    print(mode,len(completed),'/',len(keys),round(time.monotonic()-start,1),'s',flush=True)
        except BaseException:
            for f in fs:
                f.cancel()
            raise
        rows=[completed[k] for k in keys]
        if mode=='alt':
            check((folder/'main.jsonl').read_bytes()==b''.join(map(emit,rows)),'independent build disagreement')
        save(folder/(mode+'.jsonl'),b''.join(map(emit,rows)))


def analyze(folder):
    main=(folder/'main.jsonl').read_bytes()
    check(main==(folder/'alt.jsonl').read_bytes(),'alternate mismatch')
    rows=[json.loads(line) for line in main.splitlines()]
    check([x['seed'] for x in rows]==seeds(),'assignment coverage')
    payload, expected, census=[],[],{}
    # Fixed denominators: initialize all requested cells even if no sampled circuit.
    for seq in range(3):
        for regime in range(3):
            for gap in p.GAPS:
                census[seq,regime,gap]=[0,0,0]
    eligible=nonempty=active_loop=contrast=0
    for row in rows:
        seed=row['seed'];audit(row,seed)
        cap=row['capture']
        if cap is None:
            continue
        eligible+=1
        e=dict(cap,seed=str(seed))
        strands,n,prefix,h,base,gain=p.decode(e)
        if h[0]!=h[1]:
            contrast+=1
        if not n:
            continue
        nonempty+=1
        active_loop+=any(sum(s[k] for s in strands if k<len(s))
                         for k in (p.OFFSETS[i]+9+2*i for i in range(n)))
        for seq in range(3):
            payload.append(' '.join(map(str,[seed,*(p.OFFSETS.index(len(s)) for s in strands),
                           gain,seq,*strands[0],*strands[1],*prefix,*h,*base,*p.inputs(e,seq)])))
            for output,flags in p.oracle(e,seq):
                expected.append(','.join(map(str,output)))
                current=census[tuple(output[1:4])]
                for i,flag in enumerate(flags):
                    current[i]+=flag
    text='\n'.join(payload)+ ('\n' if payload else '')
    truth='\n'.join(expected)+ ('\n' if expected else '')
    for mode in ('main','alt'):
        with tempfile.TemporaryDirectory() as tmp:
            exe=p.stress.driver.old.opening.build(Path(tmp),mode,p.HERE/'persistence.cpp',customize=p.stress.customize)
            got=subprocess.check_output([exe],input=text,text=True)
            check(got==truth,'native scoring oracle mismatch '+mode)
    result=dict(assigned=len(rows),sampled=eligible,nonempty=nonempty,active_loop=active_loop,
                distinct_oldest=contrast,world_ticks=sum(x['ticks'] for x in rows),
                agent_decisions=sum(x['decisions'] for x in rows),
                at_sample=sum(x['sample_active']>0 for x in rows),records=len(expected),
                raw_sha256=sha256(truth.encode()).hexdigest(),receipt_sha256=sha256(main).hexdigest(),
                counts=[dict(sequence=p.SEQUENCES[s],regime=p.REGIMES[r],gap=g,hidden=v[0],score=v[1],action=v[2])
                        for (s,r,g),v in sorted(census.items())])
    save(folder/'summary.json',(json.dumps(result,sort_keys=True,indent=2)+'\n').encode())
    print({k:v for k,v in result.items() if k!='counts'},flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('out',type=Path)
    cli.add_argument('--mode',choices=('main','alt','analyze'),default='main')
    cli.add_argument('--jobs',type=int,choices=range(1,10),default=8)
    args=cli.parse_args()
    if args.mode=='analyze':
        analyze(args.out)
    else:
        run(args.out,args.mode,args.jobs)
