"""Restrict table addressing while keeping all genes and prices the same."""
from argparse import ArgumentParser
from pathlib import Path
import tempfile
from .. import generate as q

HERE=Path(__file__).resolve().parent


def run(folder,repeat,cross,jobs):
    if not 1<=jobs<=8:
        raise ValueError('worker count')
    alt=repeat ^ cross
    ids=q.g.REPEAT if repeat else q.g.IDS
    src=q.g.old.source.n.g.edit(q.driver(alt),
        'for(int noise:{0,1}) branch(id,pop,live,noise,1);','branch(id,pop,live,1,0);')
    folder.mkdir()
    with tempfile.TemporaryDirectory() as work:
        path=Path(work)/'four.cpp'
        path.write_text(src)
        exe=q.g.old.BASE.build(path.parent,alt,path)
        q.g.old.BASE.chunks(exe,ids.start,ids.stop,folder,jobs,width=8)


if __name__ == '__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    cli.add_argument('--repeat',action='store_true')
    cli.add_argument('--cross',action='store_true')
    cli.add_argument('--jobs',type=int,default=4)
    args=cli.parse_args()
    run(args.folder,args.repeat,args.cross,args.jobs)
