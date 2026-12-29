"""Reproduce the 512 paired starts, with two timings of the invisible sign change."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import subprocess
import tempfile
import time

HERE = Path(__file__).resolve().parent
START = 6000000
END = START+512


def build(work, alt=False, source=HERE/'sim.cpp'):
    exe = work/('early' if alt else 'late')
    flags = ['-O2','-DEARLY'] if alt else ['-O3']
    subprocess.run(['g++','-std=c++17','-Wall','-Werror',*flags,str(source),'-o',str(exe)],
                   check=True)
    return exe


def chunks(exe, start, end, folder, jobs, width=8):
    def one(first):
        data = subprocess.check_output([exe,str(first),str(min(first+width,end))])
        with (folder/f'{first}.txt').open('xb') as f:
            f.write(data)
        return len(data)
    t = time.monotonic()
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = [pool.submit(one,i) for i in range(start,end,width)]
        for n,f in enumerate(as_completed(futures),1):
            f.result()
            if n%8==0 or n==len(futures):
                print(n,len(futures),round(time.monotonic()-t,1),flush=True)


def run(folder, jobs, alt=False):
    if not 1<=jobs<=8:
        raise ValueError('worker count')
    folder.mkdir()
    with tempfile.TemporaryDirectory() as tmp:
        chunks(build(Path(tmp),alt),START,END,folder,jobs)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--jobs',type=int,default=4)
    p.add_argument('--early',action='store_true')
    a=p.parse_args()
    run(a.folder,a.jobs,a.early)
