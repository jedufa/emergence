"""Generate native two-bit experiments outside the source checkout."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import tempfile
from ..replication.generate import change

HERE=Path(__file__).resolve().parent


def generate(mode,workers=4,alt=False):
    if mode not in ('initial','even','mixed') or not 1<=workers<=8:
        raise ValueError('unknown schedule or worker count')
    src=(HERE/'evolve.cpp').read_text()
    if mode=='mixed':
        src=change(src,'x.gap=2+2*pick(food,2);',
                   '{ constexpr int lengths[]={1,2,4,5}; x.gap=lengths[pick(food,4)]; }')
    if alt:
        # Move the invisible sign change to just after the preceding signed offer.
        src=change(src,'if (!x.gap) x.sign=-x.sign;','')
        src=change(src,'x.energy+=delta;','x.energy+=delta; if (cue && x.gap) x.sign=-x.sign;')
    start=4000000 if mode=='initial' else 5000000
    with tempfile.TemporaryDirectory() as work:
        source=Path(work)/'sim.cpp'
        source.write_text(src)
        exe=source.with_suffix('')
        subprocess.run(['g++','-std=c++17','-Wall','-Werror','-O2' if alt else '-O3',
                        str(source),'-o',str(exe)],check=True)
        def run(j):
            return subprocess.check_output([exe,str(start+512*j//workers),str(start+512*(j+1)//workers)])
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return b''.join(pool.map(run,range(workers)))


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('work',type=Path)
    cli.add_argument('--workers',type=int,default=4)
    args=cli.parse_args()
    for mode in ('even','mixed','initial'):
        raw=generate(mode,args.workers) if mode!='initial' else (HERE/'residents.txt').read_bytes()
        with (args.work/(mode+'.txt')).open('xb') as f:
            f.write(raw)
        print(mode,len(raw),flush=True)
    for mode in ('initial','even','mixed'):
        if (args.work/(mode+'.txt')).read_bytes()!=generate(mode,args.workers,True):
            raise ValueError('flip timing or compilation disagreement')
        print(mode,'verified',flush=True)
