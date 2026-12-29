"""Generate the new paired streams. Run both hidden flip implementations."""
import argparse
from hashlib import sha256
from pathlib import Path
import subprocess
import tempfile

from ...replication.generate import change, PARENT, HERE as REPLICATION

HERE = Path(__file__).resolve().parent
SEEDS = range(3000000,3000512)


def generate(early):
    src = (REPLICATION.parent/'evolve.cpp').read_text()
    if sha256(src.encode()).hexdigest()!=PARENT:
        raise ValueError('unexpected colony driver')
    src = src.split('    for (int id=0;id<128;')[0]
    src = change(src,'if (gap && pick(food,6)==0) x.gap=2+pick(food,4);',
                 'if (pick(food,6)==0) x.gap=2+2*pick(food,2);')
    if early:
        src = change(src,'x.energy+=balance;', '''x.energy+=balance;
            if (cue && x.gap && gap==3) x.sign=-x.sign;''')
    else:
        src = change(src,'--x.gap; ++blanks;', '''--x.gap; ++blanks;
                if (!x.gap && (gap&1)) x.sign=-x.sign;''')
    src += f'    for (int i={SEEDS.start};i<{SEEDS.stop};++i)\n'
    src += '        for (int k:{2,3}) run(i,k,1);\n    return std::cout.flush() ? 0 : 1;\n}\n'
    with tempfile.TemporaryDirectory() as work:
        source = Path(work)/'run.cpp'
        source.write_text(src)
        exe = source.with_suffix('')
        subprocess.run(['g++','-std=c++17','-Wall','-Werror','-O2' if early else '-O3',
                        str(source),'-o',str(exe)],check=True)
        return subprocess.check_output([exe])


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    target = p.parse_args().output
    if target.exists():
        p.error('supply a new path')
    data = generate(False)
    if data!=generate(True):
        raise ValueError('flip implementations disagree')
    with target.open('xb') as f:
        f.write(data)
    print(sha256(data).hexdigest())
