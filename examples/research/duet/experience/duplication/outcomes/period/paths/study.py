"""Measure exact observation paths, checking each full source history."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from hashlib import sha256
from pathlib import Path
import argparse
import sys
import tempfile
HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[7]))
from examples.research.duet.experience.duplication.outcomes.period import study as t,four
read,check=t.read,t.check


def selected(alt=False):
    output=[]
    for p,n in [(2,22),(3,28),(4,27)]:
        source=(t.r.HERE/'data/panel.csv' if p==2 else t.HERE/f'data{p}/main.csv')
        rows=[x for x in read(source) if int(x['seed']) in t.KEYS and int(x['active'])
              and (p!=2 or x['arm']=='intake')]
        check(len(rows)==n,'wrong roster')
        strata=set()
        for row in rows:
            outcome=int(row['normal_active'])>0
            if not alt or outcome not in strata:
                output.append((p,row))
            strata.add(outcome)
    return output


def customize(cu,level,directory,alternate):
    four.customize(cu,level,directory,alternate)
    src=directory.parent/'duplication/feedback/experiment.cpp'
    text=src.read_text()
    def change(before,after):
        nonlocal text
        text=t.opening.replace(src,text,before,after)
    change('#include "../world.cpp"','#include <fstream>\n#include "../world.cpp"')
    change('bool three=false;', '#include "../outcomes/period/paths/paths.hpp"\nbool three=false;')
    change('three=law==4;', 'assert(law>=2);\n    period=law;\n    three=period!=2;')
    change('extra::law=three ? 3 : law;', 'extra::law=3;')
    change('three ? 4 : 2,limit,60', 'period,limit,60')
    change('        suppressed+=action!=alt(1,0,0);','''        if (h.age>=period && h.aux_back(period)!=h.aux_back(1)) {
            ++different_readings;
            const int other=alt(period,0,0);
            if (other!=action) {
                ++changed_actions;
                gather_rest+=(other==5 && action==0) || (other==0 && action==5);
            }
        }
        suppressed+=action!=alt(1,0,0);''')
    change('    save_state(*z,path+".entry");','''    save_state(*z,path+".entry");
    assert(c.active && !control);
    census(*z,seed,path);''')
    src.write_text(text)


def trial(exe,row,p):
    with tempfile.TemporaryDirectory() as work:
        path=Path(work)/'frame'
        actual=t.s.one(exe,int(row['seed']),p,keep=path)
        if p!=2:
            actual=t.renamed(actual)
        actual['arm']={2:'intake',3:'three',4:'four'}[p]
        check(actual==row,'original run drift '+row['seed'])
        record,=read(Path(str(path)+'.paths'))
        return record


def identity():
    return sha256(b''.join((HERE/f).read_bytes() for f in ('study.py','paths.hpp','PROTOCOL.md'))+
                  four.identity().encode()).hexdigest()+'\n'


def run(folder,mode,jobs):
    folder.mkdir(exist_ok=True)
    if (folder/'identity.txt').exists():
        check((folder/'identity.txt').read_text()==identity(),'changed inputs')
    else:
        (folder/'identity.txt').write_text(identity())
    with tempfile.TemporaryDirectory() as work,ThreadPoolExecutor(jobs) as pool:
        exe=t.opening.build(Path(work),mode,t.s.HERE/'experiment.cpp',customize=customize)
        print('Built',mode,flush=True)
        def one(p,row):
            dest=folder/(mode+'-'+str(p)+'-'+row['seed']+'.csv')
            if not dest.exists():
                t.a.table(folder,dest.name,[trial(exe,row,p)])
            result,=read(dest)
            return result
        tasks={pool.submit(one,k,row):(k,row['seed']) for k,row in selected(mode=='alt')}
        by_key={}
        for job in as_completed(tasks):
            by_key[tasks[job]]=job.result()
            print(mode,len(by_key),tasks[job],flush=True)
        t.a.table(folder,mode+'.csv',[by_key[key] for key in tasks.values()])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--mode',choices=('main','alt'),default='main')
    p.add_argument('--jobs',type=int,choices=range(1,10),default=6)
    args=p.parse_args()
    run(args.out,args.mode,args.jobs)
