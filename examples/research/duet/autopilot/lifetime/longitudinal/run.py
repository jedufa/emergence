"""Fixed later census of the same origins, no outcome-based continuation."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import tempfile
import time
from examples.research.duet.autopilot.lifetime.unselected import study as early

p=early.p
HERE=Path(__file__).resolve().parent
SAMPLE=57596
ALT=(0,51,102,153,204,255)
check,emit,save=early.check,early.emit,early.save
MASK=(1<<32)-1


def rotate(x,n):
    return ((x<<n)|(x>>(32-n)))&MASK


def rank(seed,uid):
    domain=0x71dfee
    low,high=uid&MASK,uid>>32
    x,y,z,w=low,high^rotate(domain,7),domain^rotate(high,11),rotate(low,13)
    k0,k1=seed,1
    for _ in range(10):
        a,b=0xd2511f53*x,0xcd9e8d57*z
        x,y,z,w=(b>>32)^y^k0,b&MASK,(a>>32)^w^k1,a&MASK
        k0,k1=(k0+0x9e3779b9)&MASK,(k1+0xbb67ae85)&MASK
    return x^y^z^w


def customize(cu,level,directory,alternate):
    p.stress.customize(cu,level,directory,alternate)
    src=directory.parent.parent/'autopilot/lifetime/unselected/sample.cpp'
    # directory is experience/opening; both original files exist in disposable tree.
    text=src.read_text()
    replace=p.stress.driver.old.opening.replace
    text=replace(src,text,'constexpr int sample_tick=2382;',f'constexpr int sample_tick={SAMPLE};')
    text=replace(src,text,'int main(int argc,char** argv)', 'int old_sample_main(int argc,char** argv)')
    src.write_text(text)


def identity(exe,mode):
    root=exe.parent/(mode+'-source')
    path=HERE.relative_to(early.REPO)/'late.cpp'
    names=subprocess.check_output(['g++','-std=c++20','-DDUET_UNITS=2','-MM',path],
                                  cwd=root,text=True).replace('\\\n',' ').split()[1:]
    names={(root/n).resolve().relative_to(root) for n in names}
    names.update((HERE/n).relative_to(early.REPO) for n in ('PLAN.md','run.py'))
    return ''.join(f'{sha256((root/n).read_bytes()).hexdigest()}  {n}\n' for n in sorted(names)).encode()


def audit(row,seed):
    check(row['seed']==seed and 0<row['ticks']<=57600 and
          row['ticks']<=row['decisions']<=512*row['ticks'],'origin coverage')
    check((row['ticks']>SAMPLE)==bool(row['sample_active']) and
          0<=row['eligible']<=row['sample_active']<=512 and row['births']<=row['decisions'],'census')
    roster=row['roster']
    check(len(roster)==row['eligible'] and len({v[0] for v in roster})==len(roster),'roster coverage')
    check(len({v[1] for v in roster})==len(roster),'slot uniqueness')
    for uid,slot,age,draw in roster:
        check(0<uid<=256+row['births'] and 0<=slot<512 and 7<=age<=128
              and rank(seed,uid)==draw,'independent rank mismatch')
    cap=row['capture']
    check(bool(cap)==bool(roster),'capture presence')
    if not cap:
        return
    chosen=min(roster,key=lambda x:(x[3],x[0]))
    check([int(cap[k]) for k in ('agent','slot','age')]==chosen[:3],'selected rank mismatch')
    strands,n,pre,h,base,gain=p.decode(cap)
    check(int(cap['width'])==n and len(pre)==n and len(h)==7 and len(base)==7 and gain==96,'shape')
    if not n:
        check(cap['actual']==cap['alternative']==str(base.index(max(base))),'empty action')
    else:
        for seq in range(3):
            list(p.oracle(dict(cap,seed=str(seed)),seq))


def run(folder, mode, jobs):
    folder.mkdir(exist_ok=True,parents=True)
    keys=early.seeds()
    if mode=='alt':
        keys=[keys[i] for i in ALT]
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(jobs) as pool:
        exe=p.stress.driver.old.opening.build(Path(tmp),mode,HERE/'late.cpp',customize=customize)
        stamp=identity(exe,mode)
        save(folder/(mode+'.sources'),stamp)
        cache=folder/('work-'+mode+'-'+sha256(stamp).hexdigest())
        cache.mkdir(exist_ok=True)
        def one(seed):
            dest=cache/(str(seed)+'.json')
            if not dest.exists():
                with tempfile.TemporaryDirectory() as tmp:
                    frame=Path(tmp)/'frame'
                    out=subprocess.check_output([exe,frame],input=str(seed)+'\n',text=True)
                    meta,cap,roster=out.splitlines()
                    row=dict(zip(early.META,map(int,meta.split(',')),strict=True))
                    entry=Path(str(frame)+'.entry')
                    row.update(capture=dict(zip(early.CAP,cap.split(','),strict=True)) if cap else None,
                               roster=[list(map(int,x.split(':'))) for x in roster.split()],
                               frame_sha256=sha256(entry.read_bytes()).hexdigest(),
                               prior_sha256=sha256(Path(str(entry)+'.prior').read_bytes()).hexdigest())
                    audit(row,seed)
                    save(dest,emit(row))
            row=json.loads(dest.read_bytes())
            audit(row,seed)
            return row
        results={}
        jobs_map={pool.submit(one,k):k for k in keys}
        start=time.monotonic()
        try:
            for f in as_completed(jobs_map):
                results[jobs_map[f]]=f.result()
                if len(results)%16==0 or len(results)==len(keys):
                    print(mode,len(results),'/',len(keys),round(time.monotonic()-start,1),'s',flush=True)
        except BaseException:
            for f in jobs_map:
                f.cancel()
            raise
        ordered=[results[k] for k in keys]
        if mode=='alt':
            main=[json.loads(line) for line in (folder/'main.jsonl').read_bytes().splitlines()]
            check(ordered==[main[i] for i in ALT],'alternate development drift')
        save(folder/(mode+'.jsonl'),b''.join(map(emit,ordered)))


def analyze(folder):
    main=(folder/'main.jsonl').read_bytes()
    rows=[json.loads(x) for x in main.splitlines()]
    alt=[json.loads(x) for x in (folder/'alt.jsonl').read_bytes().splitlines()]
    check([r['seed'] for r in rows]==early.seeds() and alt==[rows[i] for i in ALT],'coverage')
    previous=[json.loads(x) for x in (early.HERE/'data/main.jsonl').read_bytes().splitlines()]
    count=dict(assigned=len(rows),at_sample=0,sampled=0,nonempty=0,active_loop=0,loop_and_sense=0,
               distinct_oldest=0,world_ticks=0,agent_decisions=0)
    payload,truth=[],[]
    census={(s,r,g):[0,0,0] for s in range(3) for r in range(3) for g in p.GAPS}
    for old,row in zip(previous,rows,strict=True):
        seed=row['seed'];audit(row,seed)
        check(old['seed']==seed and (old['ticks']>=2383 or row['ticks']==old['ticks']),'early extinction drift')
        count['at_sample']+=bool(row['sample_active'])
        count['world_ticks']+=row['ticks']; count['agent_decisions']+=row['decisions']
        if not row['capture']: continue
        count['sampled']+=1
        e=dict(row['capture'],seed=str(seed))
        strands,n,pre,h,base,gain=p.decode(e)
        count['distinct_oldest']+=h[0]!=h[1]
        if not n: continue
        count['nonempty']+=1
        def gene(k): return sum(s[k] for s in strands if k<len(s))
        loop=any(gene(p.OFFSETS[i]+9+2*i) for i in range(n))
        count['active_loop']+=loop
        count['loop_and_sense']+=loop and any(gene(p.OFFSETS[i]) for i in range(n))
        for seq in range(3):
            payload.append(' '.join(map(str,[seed,*(p.OFFSETS.index(len(s)) for s in strands),
                           gain,seq,*strands[0],*strands[1],*pre,*h,*base,*p.inputs(e,seq)])))
            for output,flags in p.oracle(e,seq):
                truth.append(','.join(map(str,output)))
                for i,v in enumerate(flags): census[tuple(output[1:4])][i]+=v
    message='\n'.join(payload)+ ('\n' if payload else '')
    expected='\n'.join(truth)+ ('\n' if truth else '')
    for mode in ('main','alt'):
        with tempfile.TemporaryDirectory() as tmp:
            exe=p.stress.driver.old.opening.build(Path(tmp),mode,p.HERE/'persistence.cpp',customize=p.stress.customize)
            check(subprocess.check_output([exe],input=message,text=True)==expected,'native/Python replay drift')
    result=dict(count,records=len(truth),receipt_sha256=sha256(main).hexdigest(),
                raw_sha256=sha256(expected.encode()).hexdigest(),
                counts=[dict(sequence=p.SEQUENCES[s],regime=p.REGIMES[r],gap=g,hidden=v[0],score=v[1],action=v[2])
                        for (s,r,g),v in sorted(census.items())])
    save(folder/'summary.json',(json.dumps(result,sort_keys=True,indent=2)+'\n').encode())
    print(count,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('out',type=Path)
    cli.add_argument('--mode',choices=('main','alt','analyze'),default='main')
    cli.add_argument('--jobs',type=int,choices=range(1,10),default=8)
    args=cli.parse_args()
    if args.mode=='analyze': analyze(args.out)
    else: run(args.out,args.mode,args.jobs)
