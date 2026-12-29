"""Blind behavior classification of the sample, then paired analysis by assigned pool."""
from collections import Counter
import csv
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json

from ... import lineage as l
from ...experiment import compare
from .generate import HERE, SEEDS

SIGNS = (-1,1)
VARIANTS = tuple(product(SIGNS,repeat=2))
ARMS = {2:'stable',3:'reversing'}


@lru_cache(maxsize=16384)
def classify(g):
    if g==-1:
        return None
    l.require(l.legal(g),'genome')
    # Both action rows must rest on blank and take opposite single signs.
    # This necessary test also prunes the founder census.
    if {g%8,(g//8)%8}!={1,4}:
        return None
    labels = []
    for initial, fixed in VARIANTS:
        def policy(target, cue, good):
            return l.persistent(target,cue,good) if cue else (False,fixed)
        if l._agree(g, initial, policy):
            labels.append((initial,fixed))
    l.require(len(labels)<=1,'ambiguous action rule')
    return labels[0] if labels else None


def retained(g):
    initial, _ = classify(g)
    # Override only update(0,blank,no gain) and update(1,blank,no gain).
    edited = (g & ~(1<<8)) | (1<<14)
    l.require((g^edited) in (1<<8,1<<14) and l.preference(edited)==initial,
              'not a one-bit retention edit')
    l.require((edited ^ (g^edited))==g,'restoration')
    return edited


def label(pair):
    return ''.join('+' if x>0 else '-' for x in pair)


def census(path):
    raw = path.read_bytes()
    rows = {}
    for entry in csv.DictReader(raw.decode().splitlines()):
        r = {k:int(v) for k,v in entry.items()}
        key = r['id'],r['gap']
        l.require(key not in rows and r['mutate']==1,'assignment')
        n = r['live']
        l.require(n==256+r['births']-r['deaths']-r['displaced'] and
                  0<=n<=256 and (n==0)==(r['draw']==-1) and
                  (not n or r['ticks']==4096),'population balance')
        rows[key] = r
    l.require(set(rows)==set(product(SEEDS,ARMS)), 'coverage')
    founders = {i:l.founders(i) for i in SEEDS}
    have = {i for i in SEEDS if any(classify(g) for g in founders[i])}
    initial = {i:sum(l.hits(g)==16 for g in gs) for i,gs in founders.items()}
    codes, matches = set(),{}
    out = dict(sha256=sha256(raw).hexdigest(),assigned=len(SEEDS),founder_matches=sorted(have),
               decisions=sum(r['offers']+r['blanks'] for r in rows.values()))
    for gap, name in ARMS.items():
        labels = Counter()
        pools = set()
        for i in SEEDS:
            r = rows[i,gap]
            l.require(r['initial']==initial[i],'founder mismatch')
            if r['live']:
                l.require(r['founder'] in founders[i], 'wrong ancestry')
            p = classify(r['draw'])
            if p:
                pools.add(i)
                labels[label(p)] += 1
                codes.add(r['draw'])
        matches[name] = pools
        occupied = sum(rows[i,gap]['live']>0 for i in SEEDS)
        out[name] = dict(occupied=occupied,extinct=len(SEEDS)-occupied,matching=len(pools),
                         variants={label(p):labels[label(p)] for p in VARIANTS},
                         new=sorted(pools-have), matched_ids=sorted(pools))
    a,b = matches['reversing'], matches['stable']
    paired = compare(a,b)
    paired.update(ties=len(SEEDS)-len(a^b), both=len(a&b), neither=len(SEEDS)-len(a|b),
                  prediction=len(a)>len(b), absent_prediction=bool(a-have))
    out['paired'] = paired
    out['edits'] = {str(g):[label(classify(g)),retained(g)] for g in sorted(codes)}
    return out


if __name__=='__main__':
    print(json.dumps(census(HERE/'pools.csv'), sort_keys=True, indent=2))
