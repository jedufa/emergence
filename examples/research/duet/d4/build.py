"""Build only disposable copies of the serial W32 recurrence model."""
from pathlib import Path
from hashlib import sha256
import subprocess
import sys

from examples.research.duet.experience.duplication.recurrence import stress

HERE = Path(__file__).resolve().parent
opening = stress.driver.old.opening
REPO = opening.REPO


def customize(cu, level, directory, alternate):
    stress.customize(cu, level, directory, alternate)
    source = directory.parent.parent/'autopilot/lifetime/durable/check.cpp'
    source.write_text(opening.replace(source, source.read_text(),
                      'int main(int argc,char** argv)', 'int durable_main(int argc,char** argv)'))
    # The historical entry point is not called by either D4 binary.
    source.write_text(opening.replace(source, source.read_text(),
                      '    std::cout<<std::endl;\n}', '    std::cout<<std::endl;\n    return 0;\n}'))
    old = 'min(carrying, before + max(0, growth - waste_penalty))'
    new = 'min(carrying, before + ::d4::renewal(::d4::current,site,tick,before,growth,waste_penalty))'
    cu.write_text(opening.replace(cu, cu.read_text(), old, new))


def population(cu, level, directory, alternate):
    customize(cu, level, directory, alternate)
    # D5's empirical ceiling of 300,000 IDs excludes viable D4 populations.
    # A mating consumes two parents and each parent can mate once per tick.
    path = directory.parent.parent/'autopilot/lifetime/durable/check.cpp'
    path.write_text(opening.replace(path, path.read_text(), 'io.sequence(z.by_id,300000);', '''
    const auto elapsed=z.w.header()[kNextAbsoluteTick];
    assert(elapsed<=span*blocks+challenge);
    io.sequence(z.by_id,1+kInitialPopulation+(kCapacity/2)*elapsed);'''))


_COMPILE = """
import sys
from pathlib import Path
base, mode, name = sys.argv[1:]
sys.path.insert(0, base)
from examples.research.duet.d4 import build as b
b.opening.build(Path('.'), mode, b.HERE/name,
                customize=b.population if name in ('world.cpp', 'parents.cpp') else b.customize)
"""


def build(root, mode='main', source='world.cpp'):
    if mode not in ('main', 'alt') or root.resolve().is_relative_to(REPO):
        raise ValueError('external workspace and main/alt CPU build required')
    root.mkdir(exist_ok=True, parents=True)
    if Path(source).name != source or not source.endswith('.cpp') or not (HERE/source).is_file():
        raise ValueError('expected a D4 translation unit')
    # GCC puts __FILE__ in native assertions. Build with relative paths
    # so the temporary directory is absent from the executable and its
    # checkpoint identity. A separate process keeps concurrent builds
    # independent without changing the historical opening builder.
    subprocess.run([sys.executable, '-IBS', '-c', _COMPILE, REPO, mode, source],
                   cwd=root, check=True)
    exe = root/mode
    tree = root/(mode+'-source')
    deps = subprocess.check_output(['g++', '-std=c++20', '-DDUET_UNITS=2', '-MM',
                                   (HERE/source).relative_to(REPO)], cwd=tree, text=True)
    paths = {(tree/name).resolve().relative_to(tree) for name in deps.replace('\\\n', ' ').split()[1:]}
    manifest = ''.join(f'{sha256((tree/p).read_bytes()).hexdigest()}  {p}\n' for p in sorted(paths))
    (root/(mode+'.sources')).write_text(manifest)
    return exe
