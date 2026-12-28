"""Independent, read-only accounting of point-edit accessibility in the selected fork.

The native entry snapshot is the archived CPU boundary format. Point edits
are exhaustive +/-1 in *adult* physical strands, holding their mate strand
and observed history fixed. These are local opportunity measurements, not
offspring trials or mutation frequencies.
"""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import struct

STATE_BYTES = 265472
EXPECTED = 'a3311a0a78f948bd326814351378c524c24cb2884a55467e115adbdc4af69bd3'
ACTIONS = 7


def length(n):
    return n*(n+9)


def link(i,j):
    return length(i)+9+2*j if i>=j else length(j)+10+2*i


def sign(x):
    return (x>0)-(x<0)


def express(a, b):
    n = max(a[0], b[0])
    def g(k):
        return sum(s[1][k] if k<len(s[1]) else 0 for s in (a,b))
    return tuple((sign(g(length(i))), tuple(sign(g(link(i,j))) for j in range(i)),
                  tuple(g(length(i)+2+k) for k in range(ACTIONS))) for i in range(n))


def evaluate(net, hist):
    h = [0]*len(net)
    for x in reversed(hist[:len(net)]):
        h = [max(-1023,min(1023,s*x+sum(v*h[j] for j,v in enumerate(edges))))
             for s,edges,_ in net]
    scores = [sum(sign(v)*u[2][k] for v,u in zip(h,net)) for k in range(ACTIONS)]
    return h, tuple(x-scores[0] for x in scores)


def coefficients(net):
    # Linear polynomial in reading lags, valid before clipping.
    out = []
    for s,edges,_ in net:
        p = [s]+[0]*max(0,len(net)-1)
        for j,e in enumerate(edges):
            if e:
                for k,v in enumerate(out[j][:-1]):
                    p[k+1]+=e*v
        out.append(p)
    return out


def parse(path, agents):
    data = path.read_bytes()
    assert sha256(data).hexdigest()==EXPECTED
    p = STATE_BYTES
    def ints(n):
        nonlocal p
        res = struct.unpack_from('<'+'i'*n,data,p)
        p += 4*n
        return res
    for a in agents:
        sides = []
        for field in ('strand_a','strand_b'):
            n, = ints(1)
            assert n==int(a[field])
            values = list(struct.unpack_from('<'+'b'*length(n),data,p))
            p += length(n)
            sides.append((n,values))
        ints(4) # silent size counters
        n = max(x[0] for x in sides)
        hidden = ints(n)
        age, = ints(1)
        assert age==int(a['age'])
        hist = ints(min(age,6))
        assert tuple(int(a[f'lag{i}']) for i in range(1,len(hist)+1))==hist
        ints(2*min(age,2)) # site, realized intake pairs
        yield a,sides,hidden,hist
    assert p==len(data), (p,len(data))


def assay(folder):
    with (folder/'frame.actions.csv').open() as f:
        agents = sorted(csv.DictReader(f),key=lambda d:int(d['slot']))
    assert len(agents)==512
    census = Counter()
    mutations = Counter()
    formulas = Counter()
    marked_formulas = Counter()
    for a, sides, hidden, hist in parse(folder/'frame.entry',agents):
        original = express(*sides)
        h, old_score = evaluate(original,hist)
        assert tuple(h)==hidden, (a['agent'],h,hidden)
        n = len(original)
        depth = int(a['depth'])
        census[f'width_{n}']+=1
        census[f'depth_{depth}']+=1
        census['strand_at_cap']+=sum(s[0]==6 for s in sides)
        census['agents_at_cap']+=n==6
        if n>=3:
            coeff = coefficients(original)[2]
            label = ' '.join(map(str,coeff[:3]))
            formulas[label]+=1
            if int(a['carried_third']):
                marked_formulas[label]+=1
        # Each actual +/-1 proposal has equal weight conditional on selecting
        # a physical site. Saturated mutations are counted, too.
        for side in sides:
            for k, old in enumerate(side[1]):
                for delta in (-1,1):
                    mutations['proposals']+=1
                    new = max(-3,min(3,old+delta))
                    if new==old:
                        mutations['saturated']+=1
                        continue
                    side[1][k]=new
                    after=express(*sides)
                    side[1][k]=old
                    if after==original:
                        mutations['phenotype_unchanged']+=1
                        # Rank and links forbidden by physical order.
                        i = next(i for i in range(side[0]) if length(i)<=k<length(i+1))
                        d = k-length(i)
                        if d==1 or (d>=9 and (d==9+2*i or d%2==0)):
                            mutations['forbidden_address']+=1
                        else:
                            mutations['masked_by_signed_expression']+=1
                        continue
                    mutations['expressed_change']+=1
                    _, score=evaluate(after,hist)
                    if score!=old_score:
                        mutations['contrast_change']+=1
                    else:
                        mutations['contrast_unchanged_here']+=1
    assert mutations['proposals']==mutations['saturated']+mutations['phenotype_unchanged']+mutations['expressed_change']
    assert mutations['phenotype_unchanged']==mutations['forbidden_address']+mutations['masked_by_signed_expression']
    assert mutations['expressed_change']==mutations['contrast_change']+mutations['contrast_unchanged_here']
    payload = dict(census=dict(census),mutations=dict(mutations),row2_linear_formulas=dict(formulas),
                   marked_row2_linear_formulas=dict(marked_formulas))
    print(json.dumps(payload,indent=2,sort_keys=True))
    return payload


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    res=assay(a.folder)
    if a.out:
        with a.out.open('x') as f:
            json.dump(res,f,indent=2,sort_keys=True)
            f.write('\n')
