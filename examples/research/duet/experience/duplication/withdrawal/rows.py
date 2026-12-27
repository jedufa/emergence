"""Remove or retain the surviving marks at one physical index on the original food field."""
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
from examples.research.duet.experience.duplication.withdrawal import replay as w

HEADER = ['seed','mode','unit','operation','entries','agents',*w.r.MEASURES,'sha256']


def customize(cu,level,directory,alternate):
    path = directory.parent/'duplication/world.cpp'
    target = "    return std::cout.flush() ? 0 : 1;"
    code = """
    for (int unit=1;unit<=5;++unit) for (int retain=0;retain<=1;++retain) {
        auto subset=std::make_unique<Spare>(w);
        long removed=0,agents=0;
        for (int j=0;j<kCapacity;++j) if (z->w.alive(j)) {
            long before=removed;
            for (auto& side:subset->family[j].side) {
                for (int k=0;k<int(side.size());++k) if (side[k]) {
                    assert(k>=length(1) && k<length(6));
                    bool inside=k>=length(unit) && k<length(unit+1);
                    if (inside==bool(retain)) side.reset(k);
                }
                removed+=side.count();
            }
            agents+=removed>before;
        }
        std::cout<<seed<<','<<mode<<','<<unit<<','<<retain<<','<<removed<<','<<agents;
        trial(*z,*subset,env,2,base+"."+std::to_string(unit)+"."+std::to_string(retain),removed);
        std::cout<<'\\n';
    }
"""
    path.write_text(w.r.opening.replace(path,path.read_text(),target,code+target))


def execute(exe,case,ref):
    seed,mode = case
    with tempfile.TemporaryDirectory() as work:
        path = Path(work)/'frame'
        result = subprocess.run([exe,path],input=f'{seed} {mode}\n',capture_output=True,text=True)
        w.require(not result.returncode,result.stderr[-700:])
        old,*rows = list(csv.reader(result.stdout.splitlines()))
        def digest(suffix):
            return w.sha256(Path(str(path)+suffix).read_bytes()).hexdigest()
        old.extend(digest(suffix) for suffix in ('','.entry','.0','.1','.2'))
        w.require(old==list(map(str,ref.values())),'discovery replay')
        for row in rows:
            row.append(digest('.'+row[2]+'.'+row[3]+'.2'))
        return rows


def run(root,mode,ref):
    exe = w.r.opening.build(root,mode,w.r.HERE/'world.cpp',customize=customize)
    print('Compiled',mode,flush=True)
    with ThreadPoolExecutor(2) as pool:
        results = [pool.submit(execute,exe,k,ref[k]) for k in w.CASES]
        return w.a.encode(HEADER,[row for f in results for row in f.result()])


def check(body,ref):
    reader = csv.reader(body.decode().splitlines())
    w.require(next(reader)==HEADER,'header')
    rows = list(reader)
    w.require(len(rows)==20,'coverage')
    for i,case in enumerate(w.CASES):
        b = ref[case]
        total = 0
        for j in range(5):
            pair = rows[10*i+2*j:10*i+2*j+2]
            for side,row in enumerate(pair):
                w.require(list(map(int,row[:4]))==[*case,j+1,side],'wrong removal')
                entries,agents,n,t,d,births,paid,altered = map(int,row[4:-1])
                w.require(0<=agents<=min(entries,b['carriers']) and bool(entries)==bool(agents)
                          and 0<=n<=512 and 1<=t<=14400 and (not n or t==14400)
                          and t<=d<=512*t and 0<=births<=d and 0<=paid<=d and not altered
                          and w.a.DIGEST.fullmatch(row[-1]),'measurement')
                if entries in (0,b['marks']):
                    arm = 'remove' if entries else 'normal'
                    w.require(row[6:]==[str(b[arm+'_'+k]) for k in (*w.r.MEASURES,'sha256')],'control')
            total+=int(pair[0][4])
            w.require(sum(int(row[4]) for row in pair)==b['marks'],'complements')
        w.require(total==b['marks'],'partition')


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--replay',action='store_true')
    cli.add_argument('--out',type=Path,default=HERE/'rows.csv')
    args = cli.parse_args()
    ref = w.reference()
    if args.replay:
        with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(2) as pool:
            jobs = [pool.submit(run,Path(work),mode,ref) for mode in ('main','alt')]
            body,alt = [job.result() for job in jobs]
        w.require(body==alt,'alternate build disagreement')
        check(body,ref)
        if not args.out.exists():
            with args.out.open('xb') as f:
                f.write(body)
        w.require(body==args.out.read_bytes(),'different live rows')
        print('Both builds agreed on discovery and all treatment states.')
    check(args.out.read_bytes(),ref)
    print('Verified both complete partitions, complements and control identities.')
