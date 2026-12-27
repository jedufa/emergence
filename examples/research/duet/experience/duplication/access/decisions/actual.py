"""Resolve all previously bounded outcomes using independently replayed margins."""
import argparse
from collections import Counter
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if not __package__:
    sys.path.insert(0,str(HERE.parents[6]))
from examples.research.duet.experience.duplication.access.decisions import tighter as t
from examples.research.duet.experience.origin_link.trace import require

METRICS = 'total changed paired weak guaranteed'.split()


def estimates():
    margin = {(r['field'],r['comparison']):tuple(map(int,r['native'].split()))
              for r in t.read(HERE/'native.csv')}
    archive = t.read(t.revisit.HERE/'choices.csv')
    totals = {(mode,group):Counter() for mode in t.RULES for group in ('input','motor','all')}
    observations = []
    require(len(margin)==27 and len(archive)==54,'coverage')
    for key,base in margin.items():
        pair = [r for r in archive if (r['field'],r['comparison'])==key]
        require(len(pair)==2 and len(base)==7 and base[0]==0,'native frame')
        for side in range(2):
            row,other = pair[side],pair[1-side]
            (p,a),(q,b) = [(tuple(map(int,r['scores'].split())),int(r['action'])) for r in (row,other)]
            def best(v):
                return max(t.ACTIONS,key=lambda i:v[i]+base[i])
            require(best(p)==a and best(q)==b and a!=b,'wrong baseline')
            for mode in t.RULES:
                counts = Counter()
                for v,weight,unit,pos,delta in t.proposals(row,mode):
                    k = best(v)
                    feasible = t.possible((p,a),(q,b),v)
                    require(k in feasible,'contradiction')
                    kind = 'input' if pos<=5 else 'motor'
                    values = dict(total=weight,changed=(k!=a)*weight,paired=(k==b)*weight,
                                  weak=(v[b]-v[a]>q[b]-q[a])*weight,
                                  guaranteed=(a not in feasible)*weight)
                    counts.update(values)
                    counts['to'+str(k)] += weight
                    for group in (kind,'all'):
                        totals[mode,group].update(values)
                if counts:
                    require(sum(counts['to'+str(i)] for i in t.ACTIONS)==counts['total']==4160,'count')
                    observations.append([*[row[k] for k in t.KEYS],mode,b,
                                         *(counts[k] for k in METRICS),
                                         *(counts['to'+str(i)] for i in t.ACTIONS)])
    for item in t.read(HERE/'totals.csv'):
        c = totals[item['rule'],'all']
        for target,source in (('total','total'),('weak','weak'),('guaranteed','certain_change')):
            require(c[target]==int(item[source]),'matched lower bound')
    return {'scored.csv':t.encode(t.KEYS+['rule','other',*METRICS,*['to'+str(i) for i in t.ACTIONS]],
                                  observations),
            'measured.csv':t.encode(['rule','group',*METRICS],
                                    ([*k,*(v[i] for i in METRICS)] for k,v in totals.items()))}


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--record',action='store_true')
    args = cli.parse_args()
    for name,payload in estimates().items():
        if args.record:
            with (HERE/name).open('xb') as f:
                f.write(payload)
        require(payload==(HERE/name).read_bytes(),name)
        if name=='measured.csv':
            print(payload.decode())
