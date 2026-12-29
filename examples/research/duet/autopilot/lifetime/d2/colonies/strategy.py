"""Secondary, prospective full-policy analysis on the fresh replication pools."""
import csv
import json
from hashlib import sha256
from itertools import product
from . import experiment as x
from . import lineage as l

PIN='0c3398e03d21d9d2ffc9bac431f35c5b79fe891cc57a0b7c671ec23ab93cea47'
SEEDS=range(1000000,1000512)


def recount():
    raw=(x.HERE/'replication/pools.csv').read_bytes()
    x.check(sha256(raw).hexdigest()==PIN,'unexpected replication data')
    rows={}
    for record in csv.DictReader(raw.decode().splitlines()):
        r={k:int(v) for k,v in record.items()}
        key=r['id'],r['gap'],r['mutate']
        x.check(key not in rows,'duplicate')
        rows[key]=r
    initial={i:l.founders(i) for i in SEEDS}
    have={i for i,gs in initial.items() if any(l.preference(g) for g in gs)}
    prior={i:sum(x.passed(g) for g in gs) for i,gs in initial.items()}
    out={'initial_match':sorted(have)}
    for gap,mut in product(range(2),repeat=2):
        data=out[f'{gap}{mut}']={}
        matched,passed,earned,negative,positive=[],[],[],[],[]
        for i in SEEDS:
            r=rows[i,gap,mut]
            g=r['draw']
            x.check(prior[i]==r['initial'] and (g>=0)==bool(r['live']),'founder or sample')
            if g<0:
                continue
            x.check(r['founder'] in initial[i],'wrong lineage')
            if x.passed(g):
                passed.append(i)
            p=l.preference(g)
            if p:
                x.check(i in passed and (mut or i in have),'unexplained policy')
                matched.append(i)
                (positive if p>0 else negative).append(i)
            if x.qualifies(g,x.assess(g,i)):
                earned.append(i)
        data.update(screen=len(passed),matches=matched,positive=len(positive),negative=len(negative),
                    absent_at_start=sorted(set(matched)-have),voluntary=earned,
                    voluntary_matching=len(set(earned)&set(matched)),
                    voluntary_without_match=sorted(set(earned)-set(matched)),
                    voluntary_absent_at_start=len(set(earned)&(set(matched)-have)))
    for k in ('01','10'):
        a,b=map(lambda label:set(out[label]['matches']),('11',k))
        r=x.compare(a,b)
        r['ties']=len(SEEDS)-len(a^b)
        r['adjusted_p']=min(1,r['paired_p']*2)
        out['vs'+k]=r
    return out


if __name__=='__main__':
    print(json.dumps(recount(),sort_keys=True,indent=2))
