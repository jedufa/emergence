"""Replay all twelve survivors and keep each possible subset of start readings."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
from hashlib import sha256
import argparse
import sys
import tempfile
HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[6]))
from examples.research.duet.experience.duplication.readings import run as r
from examples.research.duet.experience.duplication.relative import analyze as a
check,read,opening=r.check,r.read,r.driver.opening
LABELS=('OES','none','ES','O','E','S','OE','OS','signO_ES','signO')
ORIGINAL=('normal','all','opposed','other')
MEASURES=(*r.s.source.old.MEASURES,'sha256','inputs_sha256')


def customize(cu,level,directory,alternate):
    r.driver.customize(cu,level,directory,alternate)
    def patch(name,*edits):
        path=directory.parent/name
        text=path.read_text()
        for before,after in edits:
            text=opening.replace(path,text,before,after)
        path.write_text(text)
    patch('growth/genome.hpp',
        ('int value=u.sense*x+u.extra_sense*(replace ? x : aux);','''const bool equal=u.sense*u.extra_sense==1;
            const bool start=u.sense==0 && u.extra_sense!=0;
            const bool block=replace || (mask==4 && !equal) || (mask==5 && !start)
                || (mask==6 && start) || (mask==7 && equal) || (mask==9 && !opposed);
            int value=u.sense*x+u.extra_sense*(block ? x : aux);
            if (mask>=8 && opposed) value=sgn(value);'''))
    patch('duplication/feedback/experiment.cpp',
        ('void branch(const Arena& source','#include "../readings/routes/cuts.hpp"\nvoid branch(const Arena& source'),
        ('#include "../world.cpp"','#include <fstream>\n#include "../world.cpp"'),
        ('for (int mask=0;mask<=3;++mask)', 'for (int mask=0;mask<=9;++mask)'),
        ('const bool same=mask==1 || (mask==2 ? opposite : mask==3 && !opposite);',
         '''// Bits O=1 E=2 S=4 select recipients of the true start reading.
                        constexpr int keep[]={7,0,6,1,2,4,3,5,7,1};
                        const int bit=opposite ? 1 : u==v ? 2 : 4;
                        const bool same=!(keep[mask]&bit);'''),
        ('y+=u*end;', '''y+=u*end;
                        if (mask>=8 && opposite) y=u*((end>start)-(end<start));'''),
        ('    save_state(*z,path+".entry");','''    save_state(*z,path+".entry");
    assert(law==1 && !control && c.active);
    explore(*z,w,env,seed,path);'''))


def selected(panel,alt=False):
    rows=[x for x in read(panel/'panel.csv') if x['arm']=='pair' and int(x['normal_active'])]
    check(len(rows)==12,'survivor count')
    patterns={}
    for x in rows:
        k=tuple(int(x[m+'_active'])>0 for m in ('opposed','other'))
        patterns.setdefault(k,x)
    check(len(patterns)==3,'original survival patterns')
    return list(patterns.values()) if alt else rows


def trial(exe,row):
    with tempfile.TemporaryDirectory() as work:
        path=Path(work)/'frame'
        actual=r.names(r.s.one(exe,int(row['seed']),1,keep=path))
        actual['arm']='pair'
        check(actual==row,'paired branch or development drift')
        data=read(Path(str(path)+'.routes'))
        for x in data:
            base=str(path)+'.mask'+x['mask']
            for suffix in ('','.inputs'):
                x['inputs_sha256' if suffix else 'sha256']=sha256(Path(base+suffix).read_bytes()).hexdigest()
        return data


def run(folder,panel,mode,jobs):
    rows=selected(panel,mode=='alt')
    folder.mkdir(exist_ok=True)
    identity=sha256(b''.join((HERE/f).read_bytes() for f in ('study.py','cuts.hpp','PROTOCOL.md'))+
                    r.fingerprint().encode()).hexdigest()+'\n'
    if (folder/'identity.txt').exists():
        check((folder/'identity.txt').read_text()==identity,'changed inputs')
    else:
        (folder/'identity.txt').write_text(identity)
    with tempfile.TemporaryDirectory() as work,ThreadPoolExecutor(jobs) as pool:
        exe=opening.build(Path(work),mode,r.s.HERE/'experiment.cpp',customize=customize)
        print('Built',mode,flush=True)
        def one(row):
            dest=folder/(mode+'-'+row['seed']+'.csv')
            if not dest.exists():
                result=trial(exe,row)
                a.table(folder,dest.name,result)
            return read(dest)
        by_seed={}
        tasks={pool.submit(one,row):row['seed'] for row in rows}
        for f in as_completed(tasks):
            by_seed[tasks[f]]=f.result()
            print(mode,len(by_seed),tasks[f],flush=True)
        a.table(folder,mode+'.csv',[x for row in rows for x in by_seed[row['seed']]])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--panel',type=Path,default=r.HERE/'data')
    p.add_argument('--mode',choices=('main','alt'),default='main')
    p.add_argument('--jobs',type=int,choices=range(1,10),default=3)
    args=p.parse_args()
    run(args.out,args.panel,args.mode,args.jobs)
