"""Generate disjoint CPU pools in original order. Never update tracked files."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
PARENT = '48451a8a80791909c24880a20e9e3982c0874327cec9d4586b25287bf3167985'
START = 1_000_000
COUNT = 512
CYCLES = ((0,1,0,1,1)*8, (0,0,0,0,3)*8, (0,0,0,0,1,0,0,0,0,5)*4)


def change(text, old, new):
    if text.count(old)!=1:
        raise ValueError(f'expected one copy of {old}')
    return text.replace(old, new)


def driver(path):
    raw = path.read_bytes()
    if sha256(raw).hexdigest()!=PARENT:
        raise ValueError('unexpected source for the colony protocol')
    original, main = raw.decode().split('int main() {')
    # Retain the original function verbatim. Extend a second copy only.
    extra = original[original.index('void run('):]
    extra = change(extra, 'void run(', 'void periodic(')
    timers = ','.join('{'+','.join(map(str,c))+'}' for c in CYCLES)
    extra = change(extra, '    int initial=0,', """
    constexpr int timers[3][40]={""" + timers + """};
    Rand phases(92615730000ULL+id);
    std::array<int,N> phase;
    for (auto& index:phase) index=pick(phases,40);
    int initial=0,""")
    extra = change(extra,'if (gap && pick(food,6)==0) x.gap=2+pick(food,4);',
                   'x.gap=timers[gap-2][phase[i]]; phase[i]=(phase[i]+1)%40;')
    extra = change(extra,'cells[k]=y;', 'cells[k]=y; phase[k]=pick(phases,40);')
    header = main[:main.index('    for (int id=')]
    return original + extra + 'int main(int argc, char** argv) {' + header + """
    if (argc!=3) return 2;
    const int low=std::stoi(argv[1]), high=std::stoi(argv[2]);
    for (int id=low;id<high;++id) {
        for (int gap:{0,1}) for (int mutation:{0,1}) run(id,gap,mutation);
        for (int gap:{2,3,4}) periodic(id,gap,1);
    }
    return std::cout.flush() ? 0 : 1;
}
"""


def generate(source, jobs, compiler):
    if not 1<=jobs<=8:
        raise ValueError('choose one to eight workers')
    with tempfile.TemporaryDirectory() as work:
        cpp, exe = Path(work)/'study.cpp', Path(work)/'study'
        cpp.write_text(driver(source))
        subprocess.run([compiler,'-std=c++17','-O3',str(cpp),'-o',str(exe)],check=True)

        def chunk(j):
            lo = START + COUNT*j//jobs
            hi = START + COUNT*(j+1)//jobs
            return subprocess.check_output([str(exe),str(lo),str(hi)]).splitlines(keepends=True)
        with ThreadPoolExecutor(max_workers=jobs) as workers:
            parts = list(workers.map(chunk,range(jobs)))
        header = parts[0][0]
        if any(part[0]!=header for part in parts) or sum(len(part)-1 for part in parts)!=COUNT*7:
            raise ValueError('incomplete panel')
        return header + b''.join(line for part in parts for line in part[1:])


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--source',type=Path,default=HERE.parent/'evolve.cpp')
    p.add_argument('--jobs',type=int,default=1)
    p.add_argument('--compiler',default='g++')
    args = p.parse_args()
    if args.output.exists():
        p.error('supply a new private output path')
    data = generate(args.source,args.jobs,args.compiler)
    with args.output.open('xb') as f:
        f.write(data)
    print(sha256(data).hexdigest())
