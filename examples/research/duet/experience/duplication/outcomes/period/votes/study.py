"""Intervene on disjoint populations of votes within the same six evolved histories."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from hashlib import sha256
from pathlib import Path
import argparse
import sys
import tempfile
HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[7]))
from examples.research.duet.experience.duplication.outcomes.period import study as t
check,read=t.check,t.read


def selected(alt=False):
    data=[x for x in read(t.HERE/'data3/main.csv') if int(x['normal_active'])]
    check(len(data)==6 and data[3]['seed']=='2816363597','selection')
    return [data[0],data[3]] if alt else data


def customize(cu,level,directory,alternate):
    t.customize(cu,level,directory,alternate)
    def patch(name,*edits):
        path=directory.parent/name
        text=path.read_text()
        for before,after in edits:
            text=t.opening.replace(path,text,before,after)
        path.write_text(text)
    patch('growth/genome.hpp',
        ('struct Circuit {','struct Circuit {\n    int isolated[6]{};'),
        ('    }\n    int size() const { return int(units.size()); }','''        assert(size()<=6);
        std::fill_n(isolated,6,0);
        int e[6]{},f[6]{},tmp[6]{};
        for (int d=1;d<=size();++d) {
            apply(e,tmp,d==1,limit,0);
            std::copy_n(tmp,size(),e);
            apply(f,tmp,0,limit,d==1);
            std::copy_n(tmp,size(),f);
            for (int i=0;i<size();++i) {
                if (f[i] && d==3) isolated[i]|=1;
                if (e[i] || (f[i] && d!=3)) isolated[i]|=2;
            }
        }
    }
    int size() const { return int(units.size()); }'''))
    patch('growth/field.hpp',
        ('test.replace,x,test.pad,extra::cut);','''test.replace,x,test.pad,extra::cut>=5 ? 3 : extra::cut);
                if (extra::cut>=5) for (int i=0;i<net.size();++i) {
                    const bool pure=net.isolated[i]==1;
                    const bool replace=extra::cut==7 || (extra::cut==5 && pure) || (extra::cut==6 && !pure);
                    if (!replace) val[i]=net.h[i];
                }'''))
    patch('duplication/feedback/experiment.cpp',
        ('#include "../world.cpp"','#include <fstream>\n#include "../world.cpp"'),
        ('void branch(const Arena& source','#include "../outcomes/period/votes/votes.hpp"\nvoid branch(const Arena& source'),
        ('    save_state(*z,path+".entry");','''    save_state(*z,path+".entry");
    assert(law==4 && c.active);
    votes(*z,w,env,seed,path);'''))


def trial(exe,row):
    with tempfile.TemporaryDirectory() as work:
        path=Path(work)/'frame'
        actual=t.renamed(t.s.one(exe,int(row['seed']),4,keep=path))
        actual['arm']='three'
        check(actual==row,'original mismatch')
        data=read(Path(str(path)+'.votes'))
        for x in data:
            base=str(path)+'.vote.'+x['mask']
            for suffix in ('','.inputs'):
                x['inputs_sha256' if suffix else 'sha256']=sha256(Path(base+suffix).read_bytes()).hexdigest()
        return data


def identity():
    return sha256(b''.join((HERE/f).read_bytes() for f in ('study.py','votes.hpp','PROTOCOL.md'))+
                  t.identity().encode()).hexdigest()+'\n'


def run(folder,mode,jobs):
    folder.mkdir(exist_ok=True)
    if (folder/'identity.txt').exists():
        check((folder/'identity.txt').read_text()==identity(),'changed inputs')
    else:
        (folder/'identity.txt').write_text(identity())
    with tempfile.TemporaryDirectory() as work,ThreadPoolExecutor(jobs) as pool:
        exe=t.opening.build(Path(work),mode,t.s.HERE/'experiment.cpp',customize=customize)
        print('Built',mode,flush=True)
        tasks={pool.submit(trial,exe,row):row['seed'] for row in selected(mode=='alt')}
        result={}
        for job in as_completed(tasks):
            result[tasks[job]]=job.result()
            print(mode,len(result),tasks[job],flush=True)
        t.a.table(folder,mode+'.csv',[x for key in tasks.values() for x in result[key]])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--mode',choices=('main','alt'),default='main')
    p.add_argument('--jobs',type=int,choices=range(1,10),default=6)
    args=p.parse_args()
    run(args.out,args.mode,args.jobs)
