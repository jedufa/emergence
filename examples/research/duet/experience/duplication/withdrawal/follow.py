"""Re-evaluate the selected row on all 16 previously tested fields, including both controls."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[5]))
from examples.research.duet.experience.duplication.withdrawal import rows

w = rows.w
HEADER = ['seed','mode','field','arm','entries',*w.r.MEASURES,'sha256']


def customize(cu,level,directory,alternate):
    path = directory.parent/'duplication/world.cpp'
    target = "    return std::cout.flush() ? 0 : 1;"
    code = """
    unsigned key;
    while (std::cin>>key) {
        const Habitat next(key,interleaved,2,limit,60);
        for (int law:{0,2,3,4}) {
            auto sub=std::make_unique<Spare>(w);
            long removed=0;
            for (int j=0;j<kCapacity;++j) if (z->w.alive(j))
                for (auto& side:sub->family[j].side) {
                    for (int k=0;k<int(side.size());++k) {
                        bool third=k>=length(2) && k<length(3);
                        if (!(law==2 || (law==3 && third) || (law==4 && !third)))
                            side.reset(k);
                    }
                    removed+=side.count();
                }
            std::cout<<seed<<','<<mode<<','<<key<<','<<law<<','<<removed;
            trial(*z,*sub,next,law==0 ? 0 : 2,base+"."+std::to_string(key)+"."+std::to_string(law),removed);
            std::cout<<'\\n';
        }
    }
"""
    path.write_text(w.r.opening.replace(path,path.read_text(),target,code+target))


def execute(exe,fields,ref):
    seed,mode = w.CASES[0]
    with tempfile.TemporaryDirectory() as work:
        path = Path(work)/'frame'
        line = ' '.join(map(str,[seed,mode,*fields]))+'\n'
        result = subprocess.run([exe,path],input=line,capture_output=True,text=True)
        w.require(not result.returncode,result.stderr[-700:])
        old,*items = list(csv.reader(result.stdout.splitlines()))
        def digest(suffix):
            return w.sha256(Path(str(path)+suffix).read_bytes()).hexdigest()
        old.extend(digest(suffix) for suffix in ('','.entry','.0','.1','.2'))
        w.require(old==list(map(str,ref.values())),'prior reproduction')
        for row in items:
            row.append(digest('.'+row[2]+'.'+row[3]+('.0' if row[3]=='0' else '.2')))
        return items


def check(body):
    source = w.reference()
    rows.check((HERE/'rows.csv').read_bytes(),source)
    with (HERE/'data/case0.csv').open() as f:
        baseline = list(csv.reader(f))[1:]
    raw = list(csv.reader(body.decode().splitlines()))
    w.require(len(raw)==65 and raw[0]==HEADER,'schema')
    survivors = []
    for i,field in enumerate(w.FIELDS[:16]):
        counts = []
        for j,(law,n) in enumerate(((0,0),(2,1673),(3,365),(4,1308))):
            row = raw[1+i*4+j]
            w.require(list(map(int,row[:5]))==[*w.CASES[0],field,law,n],'identity')
            if j<2:
                w.require(row[:4]+row[5:]==baseline[i*2+j],'disagrees with retained control')
            active,t,d,b,p,c = map(int,row[5:-1])
            w.require(0<=active<=512 and 1<=t<=14400 and (not active or t==14400) and
                      t<=d<=512*t and 0<=b<=d and 0<=p<=d and c==0 and
                      w.a.DIGEST.fullmatch(row[-1]),'outcome')
            counts.append(int(bool(active)))
        survivors.append(counts)
    print('Alive by arm',list(map(sum,zip(*survivors))))
    print('Exact pattern repeats',sum(a==d and b==c for a,b,c,d in survivors))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--replay',action='store_true')
    cli.add_argument('--jobs',type=int,default=4,choices=range(1,9))
    cli.add_argument('--out',type=Path,default=HERE/'follow.csv')
    args = cli.parse_args()
    if args.replay:
        ref = w.reference()[w.CASES[0]]
        with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(args.jobs) as pool:
            exe = w.r.opening.build(Path(work),'main',w.r.HERE/'world.cpp',customize=customize)
            futures = [pool.submit(execute,exe,w.FIELDS[i:i+2],ref) for i in range(0,16,2)]
            body = w.a.encode(HEADER,[row for f in futures for row in f.result()])
        check(body)
        if not args.out.exists():
            with args.out.open('xb') as f:
                f.write(body)
        w.require(body==args.out.read_bytes(),'different live outcomes')
    check(args.out.read_bytes())
