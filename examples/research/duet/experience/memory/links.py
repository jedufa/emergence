"""Sparse and sign-constrained alternatives on four development origins."""
import argparse
from pathlib import Path
if __package__:
    from . import explore as e
else:
    import explore as e

HEADER=e.HEADER[:16]+["topology","binary","threshold"]+e.HEADER[16:]


def grid():
    for binary in (1,0):
        for topology in (3,5,7,2,6,1,4,0):
            if (topology,binary)==(0,0):
                continue  # in base screen already
            yield e.Setup(bound=1023,bias=0),topology,binary,1
    for topology in (0,1,2,3,6,7):
        for threshold in (2,3):
            yield e.Setup(bound=1023,bias=0),topology,1,threshold
    for topology in (0,3,5,7):
        yield e.Setup(bound=1023,bias=0),topology,3,1


def validate(key,rows):
    if any(len(r)!=len(HEADER) or r[16:19]!=list(map(str,key[-3:])) for r in rows):
        raise ValueError("wrong treatment")
    e.validate(key[:-3],[r[:16]+r[19:] for r in rows])
    return rows


def cases(params):
    for setup,*extra in params:
        for i in range(4):
            yield *e.dev(i),*setup,*extra


def run(output,jobs,params):
    e.run(output,jobs,cases(params),header=HEADER,check=validate,flags=["-DEXPLORE_LINKS"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--jobs",type=int,default=3)
    args=p.parse_args()
    run(args.output,args.jobs,grid())
