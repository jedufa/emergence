"""Second build using explicit food strings instead of gap countdowns."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import tempfile

from .generate import HERE, PARENT


def programs(source, work):
    data = source.read_bytes()
    if hashlib.sha256(data).hexdigest()!=PARENT:
        raise ValueError('unexpected source')
    src=data.decode()
    src=src.replace('for (int id=0;id<128;++id)','for (int id=1000000;id<1000512;++id)')
    (work/'primary.cpp').write_text(src)
    src=src.replace('#include <array>', '#include <array>\n#include <string>')
    src=src.replace('int energy=36,','int cursor=0; int energy=36,')
    src=src.replace('    int initial=0,', '''    std::string pattern=(gap==2?"FFBFFBFB":gap==3?"FFFFFBBB":"FFFFFBFFFFFBBBBB");
        Rand phase(92615730000ULL+id);
        auto start=[&]() {
            int p=pick(phase,40);
            for (int j=0;j<64;++j) if (pattern[j%pattern.size()]=='F' && !p--) return j;
            std::abort();
        };
        int initial=0,''')
    src=src.replace('initial+=passes(g);','cells[i].cursor=start(); initial+=passes(g);')
    src=src.replace('if (x.gap) { --x.gap; ++blanks; }',"if(pattern[(x.cursor++)%pattern.size()]=='B') { ++blanks; }")
    src=src.replace('if (gap && pick(food,6)==0) x.gap=2+pick(food,4);','')
    src=src.replace('cells[k]=y;', 'cells[k]=y; cells[k].cursor=start();')
    src=src.replace('for (int gap:{0,1}) for (int mutation:{0,1}) run(id,gap,mutation);','for (int gap:{2,3,4}) run(id,gap,1);')
    (work/'periodic.cpp').write_text(src)


def verify(source, compiler):
    lines = (HERE/'pools.csv').read_bytes().splitlines(keepends=True)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        programs(source,work)
        for label in ('primary','periodic'):
            exe = work/label
            subprocess.run([compiler,'-std=c++17','-D_GLIBCXX_ASSERTIONS','-O2',
                            str(exe.with_suffix('.cpp')),'-o',str(exe)],check=True)
            selected = [lines[0]] + [line for line in lines[1:]
                        if (int(line.split(b',')[1])<2)==(label=='primary')]
            if subprocess.check_output([str(exe)])!=b''.join(selected):
                raise ValueError(label+' mismatch')
            print(label, len(selected)-1, 'rows identical')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=HERE.parent/'evolve.cpp')
    p.add_argument('--compiler',default='g++')
    args = p.parse_args()
    verify(args.source, args.compiler)
