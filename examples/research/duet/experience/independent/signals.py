"""Descriptive screening cost and ranking diagnostics for two full-earning panels."""
import argparse
import csv
from fractions import Fraction
from pathlib import Path
import sys
if __package__:
    from . import study
    from ..memory import unbroken
else:
    import study
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"memory"))
    import unbroken


def concordance(scores,labels):
    if len(scores)!=len(labels):
        raise ValueError("unmatched scores")
    wins=ties=pairs=0
    for a,x in zip(scores,labels):
        if not x:
            continue
        for b,y in zip(scores,labels):
            if y:
                continue
            pairs+=1
            wins+=int(a>b)
            ties+=int(a==b)
    if not pairs:
        raise ValueError("requires at least one success and one failure")
    return (wins+0.5*ties)/pairs


def record(name,history,early,end,field):
    # All labels are successes of the *later* intact harder test.
    y=[int(x>0) for x in end["alive"]]
    if len(y)!=96 or len(history)!=24:
        raise ValueError("expected 96 full histories")
    for i,stage in enumerate(history,1):
        share=[Fraction(int(x),max(1,int(n))) for x,n in zip(stage[field],stage["alive"])]
        majority=[int(x>Fraction(1,2)) for x in share]
        yield dict(panel=name,tick=i*2400,alive=sum(int(x>0) for x in stage["alive"]),
                   successes=sum(y),majorities=sum(majority),
                   true_positive=sum(m*k for m,k in zip(majority,y)),
                   false_positive=sum(m*(1-k) for m,k in zip(majority,y)),
                   missed=sum((1-m)*k for m,k in zip(majority,y)),
                   failed_early_but_succeeded=sum(k*int(x==0) for k,x in zip(y,early["alive"])),
                   carrier_auc=concordance(share,y),
                   population_auc=concordance(stage["alive"],y),
                   births_auc=concordance(stage["births"],y),
                   breeders_auc=concordance(stage["breeders"],y))


def rows(first,second):
    d=study.load(first,[study.seeds(i) for i in range(study.N)])
    yield from record("transfer",[d[i,"source"] for i in range(1,25)],
                      d[6,"ongoing"],d[24,"ongoing"],"compares")
    d=unbroken.load(second)
    yield from record("continuous",[d["source"+str(i)] for i in range(1,25)],
                      d["early4"],d["hard4"],"opposing")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("transfer",type=Path)
    cli.add_argument("continuous",type=Path)
    args=cli.parse_args()
    table=list(rows(args.transfer,args.continuous))
    writer=csv.DictWriter(sys.stdout,list(table[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(table)
