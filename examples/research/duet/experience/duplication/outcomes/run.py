"""Fresh CPU replication with different encodings of completed outcomes."""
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
from examples.research.duet.experience.duplication.feedback import run as s
from examples.research.duet.experience.duplication.outcomes import driver

check,read=s.require,s.source.read
ORIGINS=list(map(int,(HERE/'seeds.txt').read_text().splitlines()))
check(ORIGINS==[2815301581+8297*i for i in range(192)],'assignment changed')
ARMS=('energy','balance','polarity','intake','direction')
KEYS=[(k,i) for k in ORIGINS for i in range(5)]
ANCHOR=2936007318


def fingerprint():
    return sha256(b''.join((HERE/f).read_bytes() for f in (
        'run.py','driver.py','PROTOCOL.md','seeds.txt','../feedback/run.py','../feedback/experiment.cpp',
        '../feedback/sensor.hpp','../feedback/driver.py'))).hexdigest()


def alternate_keys(rows):
    by_key={(int(r['seed']),ARMS.index(r['arm'])):r for r in rows}
    keys=set((ORIGINS[i],a) for i in (0,95,191) for a in range(5))
    for a in range(5):
        keys.update([(k,a) for k in ORIGINS if int(by_key[k,a]['active'])][:2])
    return [k for k in KEYS if k in keys]


def anchor(discovery):
    if (discovery/'panel.csv').is_file():
        row=next(x for x in read(discovery/'panel.csv') if x['arm']=='intake' and int(x['active']))
    else:
        row=next(x for x in (json.loads((discovery/'results'/f'{k}-3.json').read_text())
                             for k in s.ORIGINS) if int(x['active']))
    check(int(row['seed'])==ANCHOR,'different first switched intake key')
    return row


def run(root,mode,jobs,discovery,controls_only=False):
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
        if not controls.exists():
            refs=[pool.submit(s.one,exe,k,0,True) for k in s.CONTROL]
            refs.append(pool.submit(s.one,exe,ANCHOR,3))
            s.write(controls,[t.result() for t in refs])
        a,b,c=read(controls)
        for ref in (a,b):
            s.check_archive(ref)
        check(c==anchor(discovery),'signed intake control drift')
        print('Verified both old controls and prior signed-input run',flush=True)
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
                row=s.one(exe,*key)
                row['arm']=ARMS[key[1]]
                tmp=path.with_suffix('.tmp')
                tmp.write_text(json.dumps(row)+'\n')
                tmp.replace(path)
            check(list(row)==s.HEADER and row['seed']==str(key[0]) and
                  row['arm']==ARMS[key[1]],'invalid record')
            if alt:
                check(row==by_key[key],f'build drift {key}')
            return row
        start=time.monotonic()
        fs={pool.submit(execute,k):k for k in tasks}
        done={}
        for i,future in enumerate(as_completed(fs),1):
            done[fs[future]]=future.result()
            if i%20==0 or i==len(tasks):
                print(f'{mode} {i}/{len(tasks)} in {time.monotonic()-start:.1f} s',flush=True)
        s.write(root/('alternate.csv' if alt else 'panel.csv'),[done[k] for k in tasks])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--jobs',type=int,default=4,choices=range(1,10))
    p.add_argument('--mode',choices=('main','alt'),default='main')
    p.add_argument('--discovery',type=Path,default=s.HERE/'data')
    p.add_argument('--controls',action='store_true')
    a=p.parse_args()
    run(a.out,a.mode,a.jobs,a.discovery,a.controls)
