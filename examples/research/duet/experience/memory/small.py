"""Two-unit alternatives. Compare continuous integer weights with signed expression."""
import argparse
from pathlib import Path
if __package__:
    from . import links
else:
    import links


def grid():
    for offset in (0,32):
        for topology in (7,1,0):
            for binary in (0,1):
                for threshold in (1,2,3):
                    if topology==7 and binary and threshold<=2:
                        continue
                    yield links.e.Setup(units=2,wide=2,offset=offset,
                                        bound=1023,bias=0),topology,binary,threshold


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--jobs",type=int,default=3)
    args=p.parse_args()
    links.run(args.output,args.jobs,grid())
