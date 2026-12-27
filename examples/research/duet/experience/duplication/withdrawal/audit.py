"""Recompute both conditional withdrawal comparisons. The original fields are excluded."""
import argparse
from collections import Counter
import csv
from fractions import Fraction
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[5]))
from examples.research.duet.experience.duplication import crosscheck
from examples.research.duet.experience.duplication.withdrawal import replay as w

LABELS = 'seed mode intact_only withdrawal_only both neither p adjusted passed'.split()


def analyze(root):
    ref = w.reference()
    for i,case in enumerate(w.CASES):
        path = root/f'case{i}.csv'
        with path.open(newline='') as f:
            reader = csv.reader(f)
            w.require(next(reader)==w.HEADER,'schema')
            rows = list(reader)
        w.require(len(rows)==32 and w.a.encode(w.HEADER,rows)==path.read_bytes(),'missing records')
        start = ref[case]['active']
        counts = Counter()
        for j in range(16):
            pair = []
            for side in range(2):
                row = rows[2*j+side]
                w.require(list(map(int,row[:4]))==[*case,w.FIELDS[16*i+j],2*side],'assignment')
                n,t,d,b,p,c = map(int,row[4:-1])
                w.require(w.a.DIGEST.fullmatch(row[-1]) and 0<=n<=min(512,start+b) and
                          1<=t<=14400 and (not n or t==14400) and t<=d<=512*t and
                          0<=b<=d and 0<=p<=d and c==0,'accounting')
                pair.append(n>0)
            counts[tuple(pair)] += 1
        a,b = counts[True,False],counts[False,True]
        p = crosscheck.exact(a,b)
        adj = min(1,p*2)
        yield [*case,a,b,counts[True,True],counts[False,False],float(p),float(adj),
               int(a>b and adj<Fraction(1,20))]


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--data',type=Path,default=HERE/'data')
    cli.add_argument('--record',action='store_true')
    args = cli.parse_args()
    body = w.a.encode(LABELS,analyze(args.data))
    target = args.data/'tests.csv'
    if args.record:
        with target.open('xb') as f:
            f.write(body)
    w.require(target.read_bytes()==body,'different tests')
    print(body.decode())
