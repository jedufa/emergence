"""Repeat the original run on disjoint starts, a second build and fresh tapes."""
from argparse import ArgumentParser
import json
from pathlib import Path
import tempfile
from .. import analysis as a

g=a.g
IDS=range(9100000,9100512)
SEED=52418813


def generate(folder,jobs):
    if not 1<=jobs<=8:
        raise ValueError('worker count')
    folder.mkdir()
    with tempfile.TemporaryDirectory() as work:
        source=Path(work)/'repeat.cpp'
        source.write_text(g.driver(True))
        exe=g.n.g.base.build(Path(work),True,source)
        g.n.g.base.chunks(exe,IDS.start,IDS.stop,folder,jobs,width=8)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--generate',action='store_true')
    p.add_argument('--jobs',type=int,default=3)
    p.add_argument('--save',type=Path)
    x=p.parse_args()
    if x.generate:
        generate(x.folder,x.jobs)
    else:
        print(json.dumps(a.report(x.folder,x.save,IDS,SEED),sort_keys=True,indent=2))
