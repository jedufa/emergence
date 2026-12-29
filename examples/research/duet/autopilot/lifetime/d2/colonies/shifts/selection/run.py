"""Recreate natural anchor populations and their matched continuations."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import subprocess
import time

from ..confirmation import generate as confirmation
from ..theory.rules import check

HERE = Path(__file__).resolve().parent
SHIFTS = confirmation.base.HERE
ORIGIN = confirmation.START
GROUP = 256


def chunks(batches):
    for k in range(batches):
        start = ORIGIN+k
        for offset in range(0,GROUP,8):
            yield [start+4*i for i in range(offset,offset+8)]


def compile_program(work,name):
    check(sha256((SHIFTS/'sim.cpp').read_bytes()).hexdigest()==confirmation.HASH,
          'source simulator changed')
    exe = work/name
    subprocess.run(['g++','-std=c++17','-Wall','-Wextra','-Werror','-O3',
                    '-I',SHIFTS,HERE/f'{name}.cpp','-o',exe],check=True)
    return exe


def ledger(i):
    path = confirmation.HERE/'ledger'/f'{i-i%8}.txt'
    prefix = f'{i} 1 1 '.encode()
    records = [s for s in path.read_bytes().splitlines(keepends=True) if s.startswith(prefix)]
    check(len(records)==3, f'archived records {i}')
    return records


def anchors(work,ids,exe):
    data = subprocess.check_output([exe,*map(str,ids)]).splitlines(keepends=True)
    check(len(data)==5*len(ids),'missing capture')
    for j,i in enumerate(ids):
        check(data[5*j:5*j+3]==ledger(i),f'historical replay mismatch {i}')
        check(int(data[5*j+3].split()[0])==i,'anchor order')
    return b''.join(data)


def series(work,step,batches,jobs):
    exe=compile_program(work,step)
    if step=='contest':
        check(subprocess.check_output([exe,'--check'])==b'ok\n','synthetic contests')
    def one(ids):
        target = work/f'{step}-{ids[0]}.txt'
        if step=='capture':
            output = anchors(work,ids,exe)
        else:
            body = (work/f'capture-{ids[0]}.txt').read_bytes().splitlines(keepends=True)
            data = b''.join(line for j,line in enumerate(body) if j%5>=3)
            output = subprocess.check_output([exe],input=data)
        part = target.with_suffix('.part')
        part.write_bytes(output)
        part.replace(target)
    start=time.monotonic()
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for j,_ in enumerate(pool.map(one,chunks(batches)),1):
            if j%4==0 or j==1:
                print(step,8*j,round(time.monotonic()-start,1),flush=True)


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('work',type=Path)
    parser.add_argument('--step',choices=['capture','contest','analyze','all'],default='all')
    parser.add_argument('--batches',type=int,choices=range(1,5),default=4)
    parser.add_argument('--jobs',type=int,choices=(1,2),default=2)
    parser.add_argument('--write',action='store_true')
    args=parser.parse_args()
    work=args.work.resolve()
    work.mkdir(parents=True,exist_ok=True)
    for step in ('capture','contest'):
        if args.step in (step,'all'):
            series(work,step,args.batches,args.jobs)
    if args.step in ('analyze','all'):
        from .analysis import report
        report(work,args.batches,args.write)


if __name__=='__main__':
    main()
