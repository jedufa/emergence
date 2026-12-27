"""Reproduce the two selected growth histories and vary only the food field after development."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[5]))
from examples.research.duet.experience.duplication import analyze as a
from examples.research.duet.experience.upkeep.run import require

r = a.r
CASES = [(3957669562,1),(3953802300,2)]
FIELDS = [4019913137+1237*i for i in range(32)]
HEADER = ['seed','mode','field','arm',*r.MEASURES,'sha256']


def customize(cu,level,directory,alternate):
    path = directory.parent/'duplication/world.cpp'
    target = "    return std::cout.flush() ? 0 : 1;"
    code = """
    unsigned field;
    while (std::cin>>field) {
        const Habitat next(field,interleaved,2,limit,60);
        for (int b:{0,2}) {
            std::cout<<seed<<','<<mode<<','<<field<<','<<b;
            trial(*z,w,next,b,base+"."+std::to_string(field),marks);
            std::cout<<'\\n';
        }
    }
"""
    path.write_text(r.opening.replace(path,path.read_text(),target,code+target))


def reference():
    main = list(a.read(a.DATA/'panel.csv'))
    a.check(main,r.SEEDS)
    selected = {(b['seed'],b['mode']):b for b in main
                if bool(b['normal_active'])!=bool(b['remove_active'])}
    require(set(selected)==set(CASES),'different disagreement set')
    return selected


def execute(exe,index,ref):
    seed,mode = CASES[index]
    fields = FIELDS[16*index:16*(index+1)]
    with tempfile.TemporaryDirectory() as work:
        path = Path(work)/'frame'
        line = ' '.join(map(str,[seed,mode,*fields]))+'\n'
        result = subprocess.run([exe,path],input=line,capture_output=True,text=True)
        require(not result.returncode,result.stderr[-700:])
        old,*rows = list(csv.reader(result.stdout.splitlines()))
        def digest(suffix):
            return sha256(Path(str(path)+suffix).read_bytes()).hexdigest()
        old.extend(digest(suffix) for suffix in ('','.entry','.0','.1','.2'))
        require(old==list(map(str,ref.values())),'original outcome or state drift')
        require(len(rows)==32,'incomplete')
        for row in rows:
            row.append(digest('.'+row[2]+'.'+row[3]))
        return rows


def simulate(out):
    ref = reference()
    with tempfile.TemporaryDirectory() as work, ThreadPoolExecutor(2) as pool:
        exe = r.opening.build(Path(work),'main',r.HERE/'world.cpp',customize=customize)
        print('Compiled paired field driver',flush=True)
        results = [pool.submit(execute,exe,i,ref[key]) for i,key in enumerate(CASES)]
        for i,result in enumerate(results):
            body = a.encode(HEADER,result.result())
            with (out/('case'+str(i)+'.csv')).open('xb') as f:
                f.write(body)
            print('Matched original history and five digests for',CASES[i],flush=True)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('out',type=Path)
    folder = cli.parse_args().out
    folder.mkdir()
    simulate(folder)
