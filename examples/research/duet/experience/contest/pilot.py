"""Development only. Test which residents remain viable in isolation."""
from pathlib import Path
import argparse
import sys
if __package__:
    from ..memory import explore as e
else:
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"memory"))
    import explore as e

MIX="marked carriers two exact het_exact hom_exact".split()
HEADER=["seed","host","payload","risk","period","rare","resident","steps",*MIX,*e.OBS]


def validate(key,rows):
    if len(rows)!=180:
        raise ValueError("incomplete pilot")
    for row in rows:
        if len(row)!=len(HEADER) or row[:2]!=list(map(str,key[:2])):
            raise ValueError("invalid pilot")
        x=dict(zip(HEADER,map(int,row)))
        if not (x["marked"]==x["carriers"]+x["two"] and x["two"]<=x["carriers"]<=x["alive"]):
            raise ValueError("invalid census")
        e.validate_counts(x,x["steps"],False,False)
    return rows


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--jobs",type=int,default=2)
    a=p.parse_args()
    e.run(a.output,a.jobs,[(*e.dev(i),2) for i in range(4)],
          Path(__file__).with_suffix(".cpp"),HEADER,validate)
