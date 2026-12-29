"""Paired evolutionary runs with shuffled packets and no access to the test."""
from argparse import ArgumentParser
from pathlib import Path
import tempfile
from ..confirmation import generate as g
from ..census import check

HERE=Path(__file__).resolve().parent
START=10000000
END=START+256
CASES=tuple((t,m) for t in (1,2) for m in (0,1,2))


def driver():
    raw=(g.base.HERE/'sim.cpp').read_bytes()
    check(g.sha256(raw).hexdigest()==g.HASH,'changed driver')
    src=g.edit(raw.decode(),'bool gap=false;', 'int next=0; unsigned char order[8]={};')
    head,rest=src.split('                int cue=0, change=0;')
    _,tail=rest.split('                tally.takes+=gather;')
    first,rest=tail.split('#ifdef EARLY')
    _,last=rest.split('#endif')
    src=head+(HERE/'packet.inc').read_text()+'                tally.takes+=gather;'+first+last
    return g.edit(src,'for (int q:{0,1,8}) for (int enabled:{0,1})',
                  'for (int q:{1,2}) for (int enabled:{0,1,2})')


def run(folder,jobs,alt=False,start=START,stop=END):
    check(1<=jobs<=8 and START<=start<stop<=END,'arguments')
    folder.mkdir()
    with tempfile.TemporaryDirectory() as work:
        source=Path(work)/'middle.cpp'
        source.write_text(driver())
        exe=g.base.build(Path(work),alt,source)
        g.base.chunks(exe,start,stop,folder,jobs,width=4)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--jobs',type=int,default=3)
    p.add_argument('--early',action='store_true',
                   help='independently code the packet interpretation and payments')
    x=p.parse_args()
    run(x.folder,x.jobs,x.early)
