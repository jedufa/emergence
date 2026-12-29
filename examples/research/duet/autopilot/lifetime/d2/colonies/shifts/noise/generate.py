"""Warm up unselected colonies and continue the live state in all four copies."""
from argparse import ArgumentParser
from pathlib import Path
import tempfile
from ..confirmation import generate as g

HERE=Path(__file__).resolve().parent
START=8000000
END=START+512


def driver(alt=False):
    data=(g.base.HERE/'sim.cpp').read_bytes()
    if g.sha256(data).hexdigest()!=g.HASH:
        raise ValueError('parent mismatch')
    prefix=data.decode().split('int main(')[0].rstrip()
    if not prefix.endswith('}'):
        raise ValueError('parent entry')
    prefix=g.edit(prefix[:-1],'void simulate(', 'std::pair<World,int> simulate(')
    prefix+='    return {pop,live};\n}\n'
    return ('#define SPLIT\n' if alt else '')+prefix+(HERE/'continue.cpp').read_text()


def run(folder,jobs,alt=False,start=START,end=END):
    if not 1<=jobs<=8 or not START<=start<end<=END:
        raise ValueError('range')
    folder.mkdir()
    with tempfile.TemporaryDirectory() as tmp:
        source=Path(tmp)/'trial.cpp'
        source.write_text(driver(alt))
        exe=g.base.build(Path(tmp),alt,source)
        g.base.chunks(exe,start,end,folder,jobs,width=4)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    cli.add_argument('--early',action='store_true')
    cli.add_argument('--jobs',type=int,default=5)
    cli.add_argument('--start',type=int,default=START)
    cli.add_argument('--end',type=int,default=END)
    a=cli.parse_args()
    run(a.folder,a.jobs,a.early,a.start,a.end)
