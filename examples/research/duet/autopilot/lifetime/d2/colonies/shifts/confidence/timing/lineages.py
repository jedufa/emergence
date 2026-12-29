"""Estimate retention effects and the matched change in those effects."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from statistics import mean, stdev
from math import sqrt
from . import families as f
from .populations import ARMS, check
from ..richer.fork import report as prior
from ... import census


def block(j,b,folder):
    pool=f.f.POOLS[j]
    raw=(folder/f'{pool}-{b}.csv').read_bytes()
    rows=list(prior.decode(raw.decode('ascii'),f.FIELDS))
    check(len(rows)==4*f.HALF,'incomplete')
    for idx,x in enumerate(rows):
        check((x['pool'],x['id'],x['gate'],x['reset'])==
              (pool,f.START[j]+b*f.HALF+idx//4,idx//2%2,idx%2),'assignment')
        data={k:v for k,v in x.items() if k!='net'}
        data.update(reverted=x['reset'],peak_tick=x['peak_tick']-f.f.TICK+prior.g.TICK)
        prior.validate(data)
        check(x['founder_visits']<=x['visits']<=x['steps'],'visits')
        check(x['gains']+x['losses']+x['wait']==x['steps'],'steps')
        check(x['net']==9*x['gains']-10*x['losses']-x['wait'],'payoff')
        x['present']=int(x['terminal']>0)
        x['touched']=int(x['founder_visits']>0)
    return [rows[k:k+4] for k in range(0,len(rows),4)],sha256(raw).hexdigest()


def interval(xs):
    n=len(xs)
    delta=mean(xs)
    half=1.959963984540054*stdev(xs)/sqrt(n)
    return dict(n=n,mean=delta,low=delta-half,high=delta+half)


def analyze(quads):
    result={}
    fields=['present','terminal','births','deaths','displaced','steps','net','touched','peak']
    for gate,arm in enumerate(ARMS):
        pairs=[row[2*gate:2*gate+2] for row in quads]
        raw={label:{name:sum(p[i][name] for p in pairs) for name in fields}
             for i,label in enumerate(['retain','reset'])}
        delta={name:interval([a[name]-b[name] for a,b in pairs]) for name in fields}
        signs=census.paired(sum(a['present']>b['present'] for a,b in pairs),
                            sum(a['present']<b['present'] for a,b in pairs),len(pairs))
        result[arm]=dict(totals=raw,paired=delta,presence=signs)
    result['interaction']={k:interval([a[k]-b[k]-c[k]+d[k] for a,b,c,d in quads])
                           for k in fields}
    result['sign_reversal']=(result['between']['paired']['present']['mean']>0>
                             result['after']['paired']['present']['mean'])
    return result


def study(write=False,folder=f.HERE/'families'):
    results={}
    for j,pool in enumerate(f.f.POOLS):
        sets=[block(j,b,folder) for b in (0,1)]
        results[str(pool)]=dict(digests=[s for _,s in sets],
                                halves=[analyze(v) for v,_ in sets],
                                combined=analyze(sets[0][0]+sets[1][0]))
    f.f.r.save(folder/'results.json',results,write)
    return results


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--write',action='store_true')
    for pool,val in study(p.parse_args().write).items():
        print(pool)
        for obj in [*val['halves'],val['combined']]:
            print([(obj[k]['totals']['retain']['present'],
                    obj[k]['totals']['reset']['present']) for k in ARMS],
                  'interaction',obj['interaction']['present'])
