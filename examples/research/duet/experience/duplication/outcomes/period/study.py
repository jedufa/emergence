"""Change only the field period for development and test specific observation lags."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from hashlib import sha256
from pathlib import Path
import argparse
import sys
import tempfile
HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[6]))
from examples.research.duet.experience.duplication.outcomes import run as r
from examples.research.duet.experience.duplication.relative import analyze as a
s,read,check=r.s,r.read,r.check
opening=r.driver.sensor.old.opening
KEYS=r.ORIGINS[::2]
BRANCHES=('normal','lag3','lag4','lag2')


def customize(cu,level,directory,alternate):
    r.driver.customize(cu,level,directory,alternate)
    def patch(name,*edits):
        path=directory.parent/name
        text=path.read_text()
        for before,after in edits:
            text=opening.replace(path,text,before,after)
        path.write_text(text)
    patch('growth/field.hpp',
          # Observer only. Keep the two-slot records for legacy snapshot readers.
          ('int sites[2]{}, amounts[2]{}, fees[2]{};',
           'int sites[2]{}, amounts[2]{}, fees[2]{}; int pos3[3]{},take3[3]{},bill3[3]{};'),
          ('sites[age%2]=site;', '''sites[age%2]=site;
        pos3[age%3]=site;
        take3[age%3]=amount;
        bill3[age%3]=fee;'''),
          ('assert(env.kind==signal || env.delay<=2);','assert(env.kind==signal || env.delay<=3);'),
          ('(env.kind==signal || env.delay<=2) &&', '(env.kind==signal || env.delay<=3) &&'),
          ('const int a=(h.age-env.delay)%2;', '''const int a=(h.age-env.delay)%3;
        if (extra::law==3) assert(h.take3[a]==h.aux_back(env.delay));'''),
          ('amount=h.amounts[a];','amount=h.take3[a];'),
          ('debit+=h.fees[a];','debit+=h.bill3[a];'),
          ('if (h.sites[a]!=','if (h.pos3[a]!='),
          ('aux_back(cut==2 && i==2 ? 1 : std::min(i,keep))',
           'aux_back(cut>=2 && i==cut ? 1 : std::min(i,keep))'))
    patch('duplication/feedback/experiment.cpp',
          ('struct Sense : Spare {','bool three=false;\nstruct Sense : Spare {'),
          ('    extra::law=law;', '    three=law==4;\n    extra::law=three ? 3 : law;'),
          ('env(seed,interleaved,2,limit,60)','env(seed,interleaved,three ? 3 : 2,limit,60)'),
          ('if (b==1) { test.replace=3;', 'if (b==1 && !three) { test.replace=3;'),
          ('extra::cut=b==2 ? 1 : b==3 ? 2 : 0;',
           'extra::cut=three ? (b==1 ? 3 : b==2 ? 4 : b==3 ? 2 : 0) : (b==2 ? 1 : b==3 ? 2 : 0);'),
          ('        ++checks;', '''        ++checks;
        if (three && j%32==7 && net.size()>0) {
            for (int lag=2;lag<=4;++lag) {
                auto copy=h;
                if (h.age>=lag) copy.auxiliary[(h.age-lag)%128]=h.aux_back(1);
                int changed[128],manual[128];
                h.replay(net,limit,changed,128,0,0,false,lag);
                copy.replay(net,limit,manual,128);
                assert(std::equal(changed,changed+net.size(),manual));
            }
        }'''))


def renamed(row):
    def fix(k):
        for old,new in zip(s.OUTCOMES,BRANCHES):
            if k.startswith(old+'_'):
                return new+k[len(old):]
        return k
    return {fix(k):v for k,v in row.items()}


def alternate(rows):
    selected={KEYS[i] for i in (0,48,95)}
    selected.update([int(x['seed']) for x in rows if int(x['active'])][:2])
    return [k for k in KEYS if k in selected]


def identity():
    return sha256((HERE/'study.py').read_bytes()+(HERE/'PROTOCOL.md').read_bytes()+
                  r.fingerprint().encode()).hexdigest()+'\n'


def run(folder,discovery,mode,jobs):
    folder.mkdir(exist_ok=True)
    stamp=folder/'identity.txt'
    if stamp.exists():
        check(stamp.read_text()==identity(),'changed inputs')
    else:
        stamp.write_text(identity())
    with tempfile.TemporaryDirectory() as work,ThreadPoolExecutor(jobs) as pool:
        exe=opening.build(Path(work),mode,s.HERE/'experiment.cpp',customize=customize)
        print('Built',mode,flush=True)
        reference=r.anchor(discovery)
        def control():
            row=s.one(exe,r.ANCHOR,3)
            check(row==reference,'two-phase anchor drift')
            a.table(folder,'control-'+mode+'.csv',[row])
            print('Anchor matched',mode,flush=True)
        anchor=pool.submit(control)
        old=read(folder/'main.csv') if mode=='alt' else []
        keys=alternate(old) if mode=='alt' else KEYS
        by_key={int(x['seed']):x for x in old}
        def one(key):
            dest=folder/(mode+'-'+str(key)+'.csv')
            if not dest.exists():
                row=renamed(s.one(exe,key,4))
                row['arm']='three'
                a.table(folder,dest.name,[row])
            row,=read(dest)
            check(row['seed']==str(key) and row['arm']=='three','key drift')
            if mode=='alt':
                check(row==by_key[key],'alternate drift')
            return row
        complete={}
        tasks={pool.submit(one,k):k for k in keys}
        for f in as_completed(tasks):
            complete[tasks[f]]=f.result()
            if len(complete)%8==0 or len(complete)==len(keys):
                print(mode,len(complete),len(keys),flush=True)
        anchor.result()
        a.table(folder,mode+'.csv',[complete[k] for k in keys])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--discovery',type=Path,default=s.HERE/'data')
    p.add_argument('--mode',choices=('main','alt'),default='main')
    p.add_argument('--jobs',type=int,choices=range(1,10),default=4)
    args=p.parse_args()
    run(args.out,args.discovery,args.mode,args.jobs)
