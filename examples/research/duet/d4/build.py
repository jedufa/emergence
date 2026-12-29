"""Build only disposable copies of the serial W32 recurrence model."""
from pathlib import Path
from hashlib import sha256
import subprocess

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


def build(root, mode='main', source='world.cpp'):
    if mode not in ('main', 'alt') or root.resolve().is_relative_to(REPO):
        raise ValueError('external workspace and main/alt CPU build required')
    root.mkdir(exist_ok=True, parents=True)
    exe = opening.build(root, mode, HERE/source, customize=customize)
    tree = root/(mode+'-source')
    deps = subprocess.check_output(['g++', '-std=c++20', '-DDUET_UNITS=2', '-MM',
                                   (HERE/source).relative_to(REPO)], cwd=tree, text=True)
    paths = {(tree/name).resolve().relative_to(tree) for name in deps.replace('\\\n', ' ').split()[1:]}
    manifest = ''.join(f'{sha256((tree/p).read_bytes()).hexdigest()}  {p}\n' for p in sorted(paths))
    (root/(mode+'.sources')).write_text(manifest)
    return exe
