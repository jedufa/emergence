"""Reproduce the two raw-reading controls with no externally supplied comparison."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from hashlib import sha256
from pathlib import Path
import argparse
import json
import sys
import tempfile
import time
HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[5]))
from examples.research.duet.experience.duplication.outcomes import run as source
from examples.research.duet.experience.duplication.readings import driver

s=source.s
check,read,ORIGINS=source.check,source.read,source.ORIGINS
ARMS=['energy','pair','duplicate']
KEYS=[(k,i) for k in ORIGINS for i in (1,2)]
BRANCHES=['normal','other','all','opposed']


def names(row):
    renames={'sign_changes':'opposed_rows','suppressed':'repeat_all','replaced':'repeat_opposed'}
    def renamed(k):
        for old,new in zip(s.OUTCOMES,BRANCHES):
            if k.startswith(old+'_'):
                return new+k[len(old):]
        return renames.get(k,k)
    return {renamed(k):v for k,v in row.items()}


def alternate_keys(rows):
    by_key={(int(r['seed']),ARMS.index(r['arm'])):r for r in rows}
    keys=set((ORIGINS[i],a) for i in (0,95,191) for a in range(1,3))
    for a in (1,2):
        keys.update([(k,a) for k in ORIGINS if int(by_key[k,a]['active'])][:2])
    return [k for k in KEYS if k in keys]


def fingerprint():
    return sha256(b''.join((HERE/f).read_bytes() for f in (
        'run.py','driver.py','PROTOCOL.md'))+source.fingerprint().encode()).hexdigest()


def anchors(folder):
    if (folder/'panel.csv').is_file():
        rows=read(folder/'panel.csv')
    else:
        rows=(json.loads((folder/'results'/f'{k}-0.json').read_text()) for k in ORIGINS)
    selected=[]
    for row in rows:
        if row['arm']=='energy' and int(row['active']):
            selected.append(row)
        if len(selected)==2:
            return selected
    raise ValueError('missing anchors')


def write(path,rows):
    if path.exists():
        check(read(path)==rows,'changed data')
    else:
        import csv
        with path.open('x',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
            w.writeheader()
            w.writerows(rows)


def run(root,mode,jobs,comparison,controls_only):
    root.mkdir(exist_ok=True)
    identity=fingerprint()+'\n'
    stamp=root/'identity.txt'
    if stamp.exists():
        check(stamp.read_text()==identity,'changed inputs')
    else:
        stamp.write_text(identity)
    with tempfile.TemporaryDirectory() as work,ThreadPoolExecutor(jobs) as pool:
        exe=driver.build(Path(work),mode)
        print('Built',mode,flush=True)
        controls=root/f'control-{mode}.csv'
        expected=anchors(comparison)
        if not controls.exists():
            refs=[pool.submit(s.one,exe,k,0,True) for k in s.CONTROL]
            refs.extend(pool.submit(s.one,exe,int(x['seed']),0) for x in expected)
            write(controls,[t.result() for t in refs])
        a,b,c,d=read(controls)
        for ref in (a,b):
            s.check_archive(ref)
        check([c,d]==expected,'energy control drift')
        print('Verified archived and paired controls',flush=True)
        if controls_only:
            return
        alt=mode=='alt'
        ref=read(root/'panel.csv') if alt else []
        tasks=alternate_keys(ref) if alt else KEYS
        by_key={(int(r['seed']),ARMS.index(r['arm'])):r for r in ref}
        folder=root/('reruns' if alt else 'results')
        folder.mkdir(exist_ok=True)
        def execute(key):
            path=folder/f'{key[0]}-{key[1]}.json'
            if path.exists():
                row=json.loads(path.read_text())
            else:
                row=names(s.one(exe,*key))
                row['arm']=ARMS[key[1]]
                tmp=path.with_suffix('.tmp')
                tmp.write_text(json.dumps(row)+'\n')
                tmp.replace(path)
            check(list(row)==list(names(dict.fromkeys(s.HEADER))) and row['seed']==str(key[0]) and
                  row['arm']==ARMS[key[1]],'invalid record')
            if alt:
                check(row==by_key[key],f'build drift {key}')
            return row
        start=time.monotonic()
        fs={pool.submit(execute,k):k for k in tasks}
        done={}
        for i,future in enumerate(as_completed(fs),1):
            done[fs[future]]=future.result()
            if i%16==0 or i==len(tasks):
                print(f'{mode} {i}/{len(tasks)} in {time.monotonic()-start:.1f} s',flush=True)
        write(root/('alternate.csv' if alt else 'panel.csv'),[done[k] for k in tasks])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--jobs',type=int,default=2,choices=range(1,10))
    p.add_argument('--mode',choices=('main','alt'),default='main')
    p.add_argument('--comparison',type=Path,default=source.HERE/'data')
    p.add_argument('--controls',action='store_true')
    a=p.parse_args()
    run(a.out,a.mode,a.jobs,a.comparison,a.controls)
