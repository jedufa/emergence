"""Generate or check a fixed set of origin records. No selection inside this sampler."""
from pathlib import Path
import argparse, csv, fcntl, io, json, os, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor,as_completed
from .build import build,source_id,sha,ROOT
from .sim import CENSUS,Session,verify,verify_arm,read_data,write_data,summary,brief,require,atomic,encode

def spec(first,n):
    require(first>=0 and 1<=n<=10000 and first+n<=100000,'invalid index range')
    return dict(first=first,n=n,multiplier=15013,start=2251000001,arms=[0,8],
                source=source_id(),sampler=sha(Path(__file__).read_bytes()),adapter=sha((ROOT/'prospect/sim.py').read_bytes()))
def generate(exe,s):
    with Session(exe,s) as session:
        obs=summary(session.start)
        branches=[session.branch(s,m) for m in (0,8)] if obs['living'] else []
        return dict(start=session.start,pre_challenge=obs,branches=branches)
def checked(d,s):
    o=d['start']
    verify(o)
    x=summary(o)
    require(x['seed']==s and x==d['pre_challenge'],'prediction changed')
    arms=d['branches']
    require(len(arms)==(2 if x['living'] else 0),'missing branch')
    for r,m in zip(arms,(0,8)): verify_arm(r,o,s,m)
    out=dict(**x,source=o['source_sha256'],prefix=o['prefix'],end=None,restricted=None,changed=None,
             challenge_ticks=0,challenge_decisions=0,sha256=sha(encode(d)))
    if arms:
        a,b=map(brief,arms)
        out.update(end=a['end'],restricted=b['end'],changed=b['altered'],challenge_ticks=a['ticks']+b['ticks'],
                   challenge_decisions=a['decisions']+b['decisions'])
    # Reconstruct the fixed census order after reading key-sorted records.
    base=list(out)
    start=base.index("seed")+1
    return {k:out[k] for k in [*base[:start],*CENSUS,*base[start+len(CENSUS):]]}
def tabulate(rows):
    out=io.StringIO()
    w=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    return out.getvalue().encode()
def counts(rows):
    live=[r for r in rows if r['living']]
    return dict(starts=len(rows),entrants=len(live),extinct_before_challenge=len(rows)-len(live),
        survived=sum(bool(r['end']) for r in live),restricted_survivors=sum(bool(r['restricted']) for r in live),
        flagged=sum(r['forecast'] for r in live),false_alarms=sum(r['forecast'] and not r['end'] for r in live),
        misses=sum(not r['forecast'] and bool(r['end']) for r in live),
        world_ticks=sum(r['dev_ticks']+r['challenge_ticks'] for r in rows),
        agent_decisions=sum(r['dev_decisions']+r['challenge_decisions'] for r in rows))
def survey(out,first,n,jobs,audit=False):
    design=spec(first,n)
    require(1<=jobs<=16,'bad worker count')
    if not audit: out.mkdir(parents=True,exist_ok=True)
    fd=os.open(out,os.O_RDONLY)
    try:
        fcntl.flock(fd,(fcntl.LOCK_SH if audit else fcntl.LOCK_EX)|fcntl.LOCK_NB)
        contract=out/'plan.json'
        directory=out/'data'
        if contract.exists():
            saved=json.loads(contract.read_text())
            if saved.get("sampler")=='8dfd7efce466a3b3c5551300a9bc5b525b02c3dafe607a8054a0762016a6a42d':
                # A and B originated before the CSV ordering fix; no changes to simulation, predictions or keys.
                require(all((directory/f'{design["start"]+i*design["multiplier"]}.z').is_file()
                            for i in range(first,first+n)),'only complete legacy tables are supported')
                design['sampler']=saved['sampler']
            require(saved==design,'origin design changed')
        else:
            require(not audit and not list(out.iterdir()),'unrecognized directory')
            atomic(contract,encode(design))
        if not audit: directory.mkdir(exist_ok=True)
        todo=[design['start']+i*design['multiplier'] for i in range(first,first+n)]
        names={str(s)+'.z' for s in todo}
        require(not {p.name for p in directory.glob('*.z')}-names,'unexpected record')
        t=time.monotonic()
        result={}
        with tempfile.TemporaryDirectory() as work:
            exe=Path(work)/'worker'
            if not audit and any(not (directory/f'{s}.z').exists() for s in todo): build(exe)
            def one(s):
                path=directory/f'{s}.z'
                if path.exists(): return checked(read_data(path),s)
                require(not audit,'missing origin')
                d=generate(exe,s)
                obs=checked(d,s)
                require(write_data(path,d)==obs['sha256'],'write mismatch')
                return obs
            with ThreadPoolExecutor(jobs) as pool:
                tasks={pool.submit(one,s):s for s in todo}
                try:
                    for done in as_completed(tasks):
                        s=tasks[done]
                        row=done.result()
                        result[s]=row
                        if not audit and (len(result)%16==0 or row['end'] or row['forecast'] or row['restricted']):
                            print('elapsed',round(time.monotonic()-t,1),'s',counts(list(result.values())),flush=True)
                except BaseException:
                    for task in tasks: task.cancel()
                    raise
        ordered=[result[s] for s in todo]
        report=counts(ordered)
        for name,content in [('origins.csv',tabulate(ordered)),('summary.json',encode(report)+b'\n')]:
            path=out/name
            if audit or path.exists(): require(path.read_bytes()==content,'summary drift '+name)
            else: atomic(path,content)
        print(out.name,report,flush=True)
        return ordered
    finally:
        os.close(fd)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--first',type=int,default=0)
    p.add_argument('--n',type=int,default=512)
    p.add_argument('--jobs',type=int,default=5)
    p.add_argument('--audit',action='store_true')
    a=p.parse_args()
    survey(a.out,a.first,a.n,a.jobs,a.audit)
