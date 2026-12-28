"""Use the same interventions in a four-phase habitat from birth."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from hashlib import sha256
from pathlib import Path
import argparse
import sys
import tempfile
if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[7]))
from examples.research.duet.experience.duplication.outcomes.period import study as t
check,read=t.check,t.read


def customize(cu,level,directory,alternate):
    t.customize(cu,level,directory,alternate)
    def patch(name,*edits):
        path=directory.parent/name
        text=path.read_text()
        for before,after in edits:
            text=t.opening.replace(path,text,before,after)
        path.write_text(text)
    # The driver flag called three selects a non-anchor history in this build.
    patch('duplication/feedback/experiment.cpp',('three ? 3 : 2,limit,60','three ? 4 : 2,limit,60'))
    patch('growth/field.hpp',
          ('int pos3[3]{},take3[3]{},bill3[3]{};', 'int pos3[4]{},take3[4]{},bill3[4]{};'),
          *((k+'[age%3]',k+'[age%4]') for k in ('pos3','take3','bill3')),
          ('(h.age-env.delay)%3','(h.age-env.delay)%4'),
          ('env.delay<=3);','env.delay<=4);'),
          ('env.delay<=3) &&','env.delay<=4) &&'))


def identity():
    return sha256((t.HERE/'four.py').read_bytes()+(t.HERE/'FOUR.md').read_bytes()+
                  t.identity().encode()).hexdigest()+'\n'


def run(folder,discovery,mode,jobs):
    folder.mkdir(exist_ok=True)
    stamp=folder/'identity.txt'
    if stamp.exists():
        check(stamp.read_text()==identity(),'changed inputs')
    else:
        stamp.write_text(identity())
    with tempfile.TemporaryDirectory() as work,ThreadPoolExecutor(jobs) as pool:
        exe=t.opening.build(Path(work),mode,t.s.HERE/'experiment.cpp',customize=customize)
        print('Built',mode,flush=True)
        reference=t.r.anchor(discovery)
        anchor=pool.submit(t.s.one,exe,t.r.ANCHOR,3)
        primary=read(folder/'main.csv') if mode=='alt' else []
        keys=t.alternate(primary) if mode=='alt' else t.KEYS
        lookup={int(row['seed']):row for row in primary}
        def one(key):
            dest=folder/(mode+'-'+str(key)+'.csv')
            if not dest.exists():
                row=t.renamed(t.s.one(exe,key,4))
                row['arm']='four'
                t.a.table(folder,dest.name,[row])
            row,=read(dest)
            check(row['seed']==str(key) and row['arm']=='four','assignment drift')
            if mode=='alt':
                check(row==lookup[key],'alternate drift')
            return row
        jobs={pool.submit(one,k):k for k in keys}
        result={}
        for job in as_completed(jobs):
            result[jobs[job]]=job.result()
            if len(result)%8==0 or len(result)==len(keys):
                print(mode,len(result),len(keys),flush=True)
        check(anchor.result()==reference,'anchor drift')
        t.a.table(folder,'control-'+mode+'.csv',[anchor.result()])
        t.a.table(folder,mode+'.csv',[result[k] for k in keys])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--discovery',type=Path,default=t.s.HERE/'data')
    p.add_argument('--mode',choices=('main','alt'),default='main')
    p.add_argument('--jobs',type=int,choices=range(1,10),default=4)
    args=p.parse_args()
    run(args.out,args.discovery,args.mode,args.jobs)
