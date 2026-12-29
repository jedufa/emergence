"""Identify every matching birth and recover the original comparison groups."""
from collections import defaultdict
import csv
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
import json
from pathlib import Path

from ..families import descent as d

HERE = Path(__file__).resolve().parent
b, r, check = d.b, d.r, d.check
digest = r.source.e.digest


@dataclass
class Cohort:
    archive: dict
    pairs: dict
    carriers: set
    mixed: dict
    children: dict

    @property
    def subjects(self):
        return sorted(self.carriers.union(self.mixed))


def identify():
    data = json.loads(r.source.SOURCE.read_bytes())
    pairs, donor = b.f.ancestry(data)
    trace = next(t[:b.TARGET] for i,_,t in r.histories() if i == b.UID)
    first, count = data['first_child'], len(data['donors'])
    check((data['seed'], first, count) == (2937091394, 173369, 43746), 'archive')
    check((b.EDIT, len(trace), b.TARGET) == (3,87,87) and trace[2][1]==22, 'probe')

    @lru_cache(maxsize=None)
    def joint(key):
        out = b.f.sparse(key, trace, b.EDIT)
        check(out == b.f.dense(key, trace, b.EDIT), 'controller disagreement')
        return b.f.classify(out, b.TARGET, (5,0), False)['joint']

    keys = {i:b.f.pair_key(pair) for i,pair in pairs.items()}
    carriers = {i for i,pair in keys.items() if joint(pair)}
    known = json.loads((b.f.HERE/'rebuild.json').read_bytes())['matches']
    earlier = [i for i in sorted(carriers) if i<=b.UID]
    check(earlier == [x['uid'] for x in known] and len(earlier)==106 and
          sum(keys[i]==keys[b.UID] for i in earlier)==105 and min(earlier)>=first,
          'previous population')
    with (b.f.HERE/'births.csv').open() as stream:
        mixed = {int(x['uid']): {k:int(v) for k,v in x.items()} for x in csv.DictReader(stream)}
    children = defaultdict(list)
    design = {}
    for i in range(first, first+count):
        p,q = sorted(donor[2*i+s]//2 for s in (0,1))
        children[p].append(i)
        children[q].append(i)
        if i+1024 >= first+count:
            continue
        parents = tuple(sorted((keys[p],keys[q])))
        options = sum(joint(b.f.pair_key(pair)) for pair in product(*parents))
        check((i not in carriers or options) and (options<4 or i in carriers), 'donation')
        if 0 < options < 4:
            width = len(r.decode(pairs[i]))
            rec = mixed[i]
            check([rec[k] for k in ('p','q','options','width','carrier')] ==
                  [p,q,options,width,int(i in carriers)], 'mixed controls')
            design[i] = dict(options=options, carrier=int(i in carriers), matched=(parents,width))
    strata = d.strata(design, 'matched')
    labels = {i:j for j,(c,a) in enumerate(strata,1) for i in c+a}
    check(design.keys() == mixed.keys() and len(mixed)==275 and len(carriers.intersection(mixed))==91
          and len(labels)==105 and len(carriers.intersection(labels))==48, 'coverage')
    for i,rec in mixed.items():
        kids = sum(c<=i+1024 for c in children[i])
        check((rec['matched'],rec['parent_1024'],rec['children_1024'])==
              (labels.get(i,0),int(kids>0),kids), 'prior comparison drift')
    return Cohort(data, pairs, carriers, mixed, children)
