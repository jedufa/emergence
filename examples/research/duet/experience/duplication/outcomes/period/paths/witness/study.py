"""Reproduce the observed switches and recover the physical strands for independent replay."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from hashlib import sha256
from pathlib import Path
import argparse
import sys
import tempfile
HERE=Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[8]))
from examples.research.duet.experience.duplication.outcomes.period.paths import study as s
t,read,check=s.t,s.read,s.check


def selected():
    picked=[]
    for p,x in s.selected():
        if int(x['normal_active']) and (p!=2 or not picked):
            picked.append((p,x))
    check([k for k,x in picked]==[2]+[3]*6+[4],'roster')
    return picked


def customize(cu,level,directory,alternate):
    s.customize(cu,level,directory,alternate)
    text=t.opening.replace(cu,cu.read_text(),'__device__ int controller_action(',
                           'int score_capture[7]{};\n__device__ int controller_action(')
    text=t.opening.replace(cu,text,'        if (action == 5) score += gather_offset;',
            '        if (action == 5) score += gather_offset;\n        score_capture[action]=score;')
    cu.write_text(text)
    src=directory.parent/'duplication/feedback/experiment.cpp'
    text='#include <sstream>\n'+src.read_text()
    def change(before,after):
        nonlocal text
        text=t.opening.replace(src,text,before,after)
    change('bool three=false;', '#include "../outcomes/period/paths/witness/capture.hpp"\nbool three=false;')
    change('                ++changed_actions;', '''                ++changed_actions;
                record_choice(z,j,action,other,values,score);''')
    change('    census(*z,seed,path);','''    census(*z,seed,path);
    std::ofstream out(path+".choice");
    out<<"agent,slot,decision,age,actual,alternative,gain,energy,harvest,factual_hidden,altered_hidden,"
         "native_scores,factual_adjustments,altered_adjustments,first_strand,second_strand"<<"\\n";
    if (!evidence.empty()) out<<evidence<<"\\n";
    out.close();
    assert(out);''')
    src.write_text(text)


def trial(exe,row,p):
    with tempfile.TemporaryDirectory() as work:
        path=Path(work)/'frame'
        actual=t.s.one(exe,int(row['seed']),p,keep=path)
        if p!=2:
            actual=t.renamed(actual)
        actual['arm']={2:'intake',3:'three',4:'four'}[p]
        check(actual==row,'original drift')
        record,=read(Path(str(path)+'.paths'))
        check(record in read(s.HERE/'data/main.csv'),'census drift')
        choices=read(Path(str(path)+'.choice'))
        check(len(choices)<=1,'too many examples')
        return [dict(seed=row['seed'],period=p,**x) for x in choices]


def identity():
    return sha256(b''.join((HERE/f).read_bytes() for f in ('study.py','capture.hpp','PROTOCOL.md'))+
                  s.identity().encode()).hexdigest()+'\n'


def run(folder,mode,jobs):
    folder.mkdir(exist_ok=True)
    if (folder/'identity.txt').exists():
        check((folder/'identity.txt').read_text()==identity(),'changed inputs')
    else:
        (folder/'identity.txt').write_text(identity())
    with tempfile.TemporaryDirectory() as work,ThreadPoolExecutor(jobs) as pool:
        exe=t.opening.build(Path(work),mode,t.s.HERE/'experiment.cpp',customize=customize)
        print('Built',mode,flush=True)
        tasks={pool.submit(trial,exe,row,k):(k,row['seed']) for k,row in selected()}
        result={}
        for job in as_completed(tasks):
            result[tasks[job]]=job.result()
            print(mode,len(result),tasks[job],flush=True)
        t.a.table(folder,mode+'.csv',[x for key in tasks.values() for x in result[key]])
        t.a.table(folder,mode+'-roster.csv',[dict(period=k,seed=v,example=len(result[k,v]))
                                            for k,v in tasks.values()])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--mode',choices=('main','alt'),default='main')
    p.add_argument('--jobs',type=int,choices=range(1,10),default=4)
    args=p.parse_args()
    run(args.out,args.mode,args.jobs)
