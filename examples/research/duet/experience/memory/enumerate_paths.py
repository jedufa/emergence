"""Exhaustive signed two-unit truth table for the pre-clipping numerical identity."""
from collections import Counter
import csv
from itertools import product
import sys


def classify(values):
    u,v,a,b,c,d=values
    # h0' = u*x + a*h0 + b*h1, h1' = v*x + c*h0 + d*h1
    aa=(a*a+b*c,b*(a+d),c*(a+d),d*d+b*c)
    # Construct the two-step input and response explicitly on a basis.
    def step(state,x):
        p,q=state
        return u*x+a*p+b*q,v*x+c*p+d*q
    def response(history):
        p,q,first,last=history
        return step(step((p,q),first),last)
    basis=[response([int(j==i) for j in range(4)]) for i in range(4)]
    paths=[k for k,h in enumerate(zip(*basis))
           if h[:2]==(0,0) and h[3] and h[2]==-h[3]]
    if not paths:
        return "absent",-1,0
    assert len(paths)==1 and aa==(0,0,0,0) and a+d==0
    k=paths[0]
    gain=(u,v)[k]
    cyclic=bool(a or d or b*c)
    if cyclic:
        assert all((a,b,c,d)) and (a,d)[k]==-1 and (u,v)[1-k]==0
    else:
        assert not a and not d and bool(b)!=bool(c) and u and v
    for p,q,first,last in product((-6,0,3),repeat=4):
        assert response((p,q,first,last))[k]==gain*(last-first)
    return "loop" if cyclic else "direct",k,gain


def records():
    for values in product((-1,0,1),repeat=6):
        yield (*values,*classify(values))


if __name__=="__main__":
    rows=list(records())
    print(Counter(r[6] for r in rows),file=sys.stderr)
    w=csv.writer(sys.stdout,lineterminator="\n")
    w.writerow("u v a b c d kind unit sign".split())
    w.writerows(rows)
