"""Change only the field seed for selected CPU histories after development."""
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
FIELDS=(1597218137,1597231518,1597244899)
LAGS=(0,2,3,4)


def selected(folder,period,alt):
    rows=[row for row in read(folder/'main.csv') if any(int(row[k+'_active']) for k in t.BRANCHES)]
    check(len(rows)==(7 if period==3 else 1),'unexpected population count')
    patterns={}
    for row in rows:
        mask=tuple(int(row[k+'_active'])>0 for k in t.BRANCHES)
        patterns.setdefault(mask,row)
    return list(patterns.values()) if alt else rows


def customize(cu,level,directory,alternate):
    four.customize(cu,level,directory,alternate)
    src=directory.parent/'duplication/feedback/experiment.cpp'
    text=src.read_text()
    def change(before,after):
        nonlocal text
        text=t.opening.replace(src,text,before,after)
    change('#include "../world.cpp"','#include <fstream>\n#include "../world.cpp"')
    change('void branch(const Arena& source',
           '#include "../outcomes/period/fields/replay.hpp"\nvoid branch(const Arena& source')
    # Both codes select signed intake. Code 3 now denotes three phases.
    change('three=law==4;', 'assert(law==3 || law==4);\n    three=true;')
    change('three ? 4 : 2,limit,60', 'law,limit,60')
    change('    save_state(*z,path+".entry");','''    save_state(*z,path+".entry");
    assert(c.active && !control);
    fields(*z,w,seed,law,path);''')
    src.write_text(text)


def trial(exe,row,period):
    with tempfile.TemporaryDirectory() as work:
        path=Path(work)/'frame'
        actual=t.renamed(t.s.one(exe,int(row['seed']),period,keep=path))
        actual['arm']='three' if period==3 else 'four'
        check(actual==row,'original run drift')
        data=read(Path(str(path)+'.fields'))
        for x in data:
            base=str(path)+'.field.'+x['field']+'.'+x['lag']
            for suffix in ('','.inputs'):
                x['inputs_sha256' if suffix else 'sha256']=sha256(Path(base+suffix).read_bytes()).hexdigest()
        return data


def identity():
    return sha256(b''.join((HERE/f).read_bytes() for f in ('study.py','replay.hpp','PROTOCOL.md'))+
                  four.identity().encode()).hexdigest()+'\n'


def run(folder,three,fourth,mode,jobs):
    folder.mkdir(exist_ok=True)
    if (folder/'identity.txt').exists():
        check((folder/'identity.txt').read_text()==identity(),'changed inputs')
    else:
        (folder/'identity.txt').write_text(identity())
    with tempfile.TemporaryDirectory() as work,ThreadPoolExecutor(jobs) as pool:
        exe=t.opening.build(Path(work),mode,t.s.HERE/'experiment.cpp',customize=customize)
        print('Built',mode,flush=True)
        def one(period,row):
            dest=folder/(mode+'-'+str(period)+'-'+row['seed']+'.csv')
            if not dest.exists():
                t.a.table(folder,dest.name,trial(exe,row,period))
            return read(dest)
        tasks={pool.submit(one,k,row):(k,row['seed']) for k,p in [(3,three),(4,fourth)]
               for row in selected(p,k,mode=='alt')}
        by_key={}
        for job in as_completed(tasks):
            by_key[tasks[job]]=job.result()
            print(mode,len(by_key),tasks[job],flush=True)
        t.a.table(folder,mode+'.csv',[x for key in tasks.values() for x in by_key[key]])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('--three',type=Path,default=t.HERE/'data3')
    p.add_argument('--four',type=Path,default=t.HERE/'data4')
    p.add_argument('--mode',choices=('main','alt'),default='main')
    p.add_argument('--jobs',type=int,choices=range(1,10),default=4)
    args=p.parse_args()
    run(args.out,args.three,args.four,args.mode,args.jobs)
