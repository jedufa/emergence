"""Development follow-up. All units can take any role by changing their rank."""
import argparse
from pathlib import Path
if __package__:
    from . import links
else:
    import links


def grid():
    for offset in (0,32):
        for units in (2,3,4):
            for threshold in (1,2):
                for mu in (4,8,16):
                    if offset==32 and units==3 and mu==8:
                        continue
                    yield links.e.Setup(units=units,wide=units,offset=offset,
                                        bound=1023,bias=0,mu=mu),7,1,threshold


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--jobs",type=int,default=3)
    args=p.parse_args()
    links.run(args.output,args.jobs,grid())
