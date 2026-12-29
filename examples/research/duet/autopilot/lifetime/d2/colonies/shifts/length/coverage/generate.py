"""Introduce a previously missing pause length in a parallel active branch."""
from argparse import ArgumentParser
from pathlib import Path
import tempfile
from ..repeat import run as r

g=r.g
IDS=r.IDS[:256]
HERE=Path(__file__).resolve().parent


def driver():
    edit=g.n.g.edit
    src=edit(g.driver(True),'Random length(61021200000ULL+id);',
             'Random extra(64014000000ULL+id); Random length(61021200000ULL+id);')
    src=edit(src,'x.gap=durations[length(4)];',
             'x.gap=durations[length(4)]; if (extra(5)==0) x.gap=3;')
    return edit(src,'for(int enabled:{0,1}) branch(id,pop,live,noise,enabled);',
                'branch(id,pop,live,noise,1);')


def run(folder,jobs):
    if not 1<=jobs<=8:
        raise ValueError('worker count')
    folder.mkdir()
    with tempfile.TemporaryDirectory() as work:
        source=Path(work)/'coverage.cpp'
        source.write_text(driver())
        exe=g.n.g.base.build(Path(work),True,source)
        g.n.g.base.chunks(exe,IDS.start,IDS.stop,folder,jobs,width=8)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--jobs',type=int,default=2)
    a=p.parse_args()
    run(a.folder,a.jobs)
