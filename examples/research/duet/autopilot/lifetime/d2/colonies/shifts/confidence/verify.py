"""Re-run all assigned forks with the alternate build and compare every byte."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import tempfile
from . import generate as g, ledger
from .richer import generate as rich


def contents(folder):
    return b''.join(p.read_bytes() for p in sorted(folder.glob('*.txt')))


def verify(folder, jobs):
    ledger.check(1 <= jobs <= 8,'worker count')
    folder.mkdir()
    out = {}
    for driver, tag in ((g,'original'),(rich,'rich')):
        for repeat in (False,True):
            ids = g.REPEAT if repeat else g.IDS
            source = driver.HERE/'repeat' if repeat else driver.HERE
            key = tag+('_repeat' if repeat else '')
            dest = folder/key
            dest.mkdir()
            with tempfile.TemporaryDirectory() as work:
                cpp = Path(work)/'cross.cpp'
                cpp.write_text(driver.driver(not repeat))
                exe = g.old.BASE.build(Path(work),not repeat,cpp)
                g.old.BASE.chunks(exe,ids.start,ids.stop,dest,jobs,width=8)
            data = contents(dest)
            ledger.check(data and data==contents(source/'ledger'),'simulation discrepancy')
            out[key] = dict(pools=len(ids),bytes=len(data),sha256=sha256(data).hexdigest(),
                            alternate=not repeat)
            print('match',key,flush=True)
    return out


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    cli.add_argument('--jobs',type=int,default=4)
    args = cli.parse_args()
    print(json.dumps(verify(args.folder,args.jobs),sort_keys=True))
