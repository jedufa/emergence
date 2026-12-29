"""Reproduce the two flat branches before testing the matched timing fork."""
from pathlib import Path
import tempfile
import subprocess
from . import generate as g
from .populations import check


def flat(alt):
    with tempfile.TemporaryDirectory() as work:
        source=Path(work)/'flat.cpp'
        source.write_text(g.driver(alt,flat=True))
        exe=g.BASE.build(source.parent,alt,source)
        for pool in g.family.POOLS:
            reference=g.family.reference(pool)
            target=b''.join(line for line in reference.splitlines(keepends=True)
                            if not line.startswith(b'b ') or line.split()[2]==b'1')
            got=subprocess.check_output([exe,str(pool),str(pool+1)])
            check(target==got,'flat replay '+str(pool))
            print(pool,'alternate' if alt else 'ordinary',len(got),'bytes matched',flush=True)


if __name__=='__main__':
    flat(False)
    flat(True)
