"""Generate unrestricted birth captures and three-rate paired continuations."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import subprocess
import time

from ...confirmation.generate import edit
from ...theory.rules import check
from ...theory import exact
from .. import run as primary

HERE = Path(__file__).resolve().parent


def unrestricted():
    src = (primary.HERE/'capture.cpp').read_text()
    src = edit(src,'World pop{}, anchor{};', '''Random other(31579900000ULL+id);
    World pop{}, anchor{};''')
    src = edit(src,'pop[j]={duplicate(a,b,init(4096)),2*signs(2)-1,signs(2)};',
               '''(void)init(4096);
        Word g=a+8*b;
        g|=Word(legal[other(6)])<<6;
        g|=Word(legal[other(6)])<<9;
        g|=(other.core()&((Word(1)<<48)-1))<<12;
        pop[j]={g,2*signs(2)-1,signs(2)};''')
    return edit(src,'snapshot(id,1,1,cut','snapshot(id,1,2,cut')


def experiment(fresh):
    src = (primary.HERE/'contest.cpp').read_text()
    src = edit(src,'for (int q : {1,8})','for (int q : {0,1,8})')
    if fresh:
        src = edit(src,'9811000000000ULL','9813000000000ULL')
        src = edit(src,'9812000000000ULL','9814000000000ULL')
    return src


def controlled(fresh):
    """Same q=0 tape, focal children start from the unedited parental table."""
    src = experiment(fresh)
    src = edit(src,'const Tape& tape, Word seed)', 'const Tape& tape, Word seed, Word source=UINT64_MAX)')
    src = edit(src,'Word kid=x.g;', 'Word kid=(marked && source!=UINT64_MAX) ? source : x.g;')
    src = edit(src,'simulate(pop,focal,mutant,s,q,tape,reserve);',
               'simulate(pop,focal,mutant,s,q,tape,reserve,parent);')
    return edit(src,'for (int q : {0,1,8})','for (int q : {0})')


def build(work,name,text):
    check(sha256((primary.SHIFTS/'sim.cpp').read_bytes()).hexdigest()==primary.confirmation.HASH,
          'source simulator changed')
    exe=work/name
    source=work/f'{name}.cpp'
    source.write_text(text)
    subprocess.run(['g++','-std=c++17','-Wall','-Wextra','-Werror','-O3',
                    '-I',primary.SHIFTS,'-I',primary.HERE,source,'-o',exe],check=True)
    return exe


def ledger(i):
    path = primary.confirmation.HERE/'ledger'/f'{i-i%8}.txt'
    records = [s for s in path.read_bytes().splitlines(keepends=True)
               if s.startswith(f'{i} 1 2 '.encode())]
    check(len(records)==3, f'archived records {i}')
    return records


def series(work,step,original,jobs):
    capture = step=='capture'
    isolated = step.startswith('direct-')
    text = unrestricted() if capture else experiment(step=='new')
    if isolated:
        text = controlled(step=='direct-new')
    exe = build(work,step,text)
    if not capture:
        check(subprocess.check_output([exe,'--check'])==b'ok\n','synthetic contests')
    def one(ids):
        target = work/f'{step}-{ids[0]}.txt'
        if capture:
            payload = subprocess.check_output([exe,*map(str,ids)])
            lines = payload.splitlines(keepends=True)
            check(len(lines)==5*len(ids),'batch length')
            for j,i in enumerate(ids):
                check(lines[5*j:5*j+3]==ledger(i),f'unrestricted history {i}')
                check(int(lines[5*j+3].split()[0])==i,'assignment')
        else:
            base = original if step.endswith('old') else work
            records = (base/f'capture-{ids[0]}.txt').read_bytes().splitlines(keepends=True)
            check(len(records)==5*len(ids),'capture count')
            data = bytearray()
            for j in range(len(ids)):
                meta,world = records[5*j+3:5*j+5]
                numbers = meta.split()
                if isolated and not (int(numbers[1]) and exact.classify(int(numbers[7]))==1):
                    continue
                data.extend(meta+world)
            payload = subprocess.check_output([exe],input=data)
        part = target.with_suffix('.part')
        part.write_bytes(payload)
        part.replace(target)
    start=time.monotonic()
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for j,_ in enumerate(pool.map(one,primary.chunks(4)),1):
            if j%8==0 or j==1:
                print(step,8*j,round(time.monotonic()-start,1),flush=True)


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('primary',type=Path,help='work directory from selection.run')
    parser.add_argument('work',type=Path,help='separate validation work directory')
    parser.add_argument('--step',choices=['capture','contest','control','analyze','all'],default='all')
    parser.add_argument('--jobs',type=int,choices=(1,2),default=2)
    parser.add_argument('--write',action='store_true')
    args=parser.parse_args()
    work=args.work.resolve()
    original=args.primary.resolve()
    check(work!=original,'work directories must differ')
    work.mkdir(parents=True,exist_ok=True)
    if args.step in ('capture','all'):
        series(work,'capture',original,args.jobs)
    if args.step in ('contest','all'):
        for name in ('new','old'):
            series(work,name,original,args.jobs)
    if args.step in ('control','all'):
        for name in ('direct-new','direct-old'):
            series(work,name,original,args.jobs)
    if args.step in ('analyze','all'):
        from .analysis import report
        report(work,original,args.write)


if __name__=='__main__':
    main()
