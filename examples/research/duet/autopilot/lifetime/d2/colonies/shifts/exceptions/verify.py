"""Cross-build replay of every warmup, clean and exposed population record."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import tempfile
from . import generate as g, ledger


def verify(folder, jobs):
    ledger.check(1<=jobs<=8,'worker count')
    folder.mkdir()
    out = {}
    for tag,ids,alt,source in [('first',g.IDS,True,g.HERE),('repeat',g.REPEAT,False,g.HERE/'repeat')]:
        dest = folder/tag
        dest.mkdir()
        with tempfile.TemporaryDirectory() as work:
            cpp = Path(work)/'cross.cpp'
            cpp.write_text(g.driver(alt))
            exe = g.BASE.build(Path(work),alt,cpp)
            g.BASE.chunks(exe,ids.start,ids.stop,dest,jobs,width=16)
        def contents(path):
            return b''.join(p.read_bytes() for p in sorted(path.glob('*.txt')))
        data = contents(dest)
        ledger.check(data==contents(source/'ledger'),'simulation discrepancy')
        out[tag] = dict(pools=len(ids),bytes=len(data),sha256=sha256(data).hexdigest(),
                        alternate=alt)
    return out


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    cli.add_argument('--jobs',type=int,default=4)
    args = cli.parse_args()
    print(json.dumps(verify(args.folder,args.jobs),sort_keys=True))
