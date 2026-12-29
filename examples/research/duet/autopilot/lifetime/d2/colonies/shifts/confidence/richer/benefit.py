"""Revert the observed first-gain edit and test other pools' loss transitions."""
from argparse import ArgumentParser
import csv
from collections import defaultdict, Counter
from . import intervene as v, report as q
from .. import assay as a, report as r

REGIMES = dict(exposed=(16,1),matched=(121,0),slow=(16,0))


def targets(repeat=False):
    root = q.g.HERE/'repeat' if repeat else q.g.HERE
    by_pool = defaultdict(list)
    with (root/'hits.csv').open() as f:
        for x in csv.DictReader(f):
            if x['arm']=='exposed' and 'birth_full' in x['traits'].split('+'):
                by_pool[int(x['pool'])].append((-int(x['occupants']),x['code']))
    return {i:sorted(group) for i,group in sorted(by_pool.items())}


def weaken(code):
    t = a.archive.machine(code, True)
    z = list(code)
    sites = set()
    for k in a.SIGNS:
        if a.gradient(t,k)!=31:
            continue
        low = t[0][k][2]
        dest = t[low][k][1]
        high = low
        for _ in range(5):
            high = t[high][k][2]
            site = 8+6*high+2*k
            a.check(a.select(t,dest)==2-k and a.select(t,t[high][k][1])==k,'preference')
            sites.add(site)
            z[site] = str(dest)
    a.check(bool(sites),'no intervention')
    return ''.join(z),sorted(sites)


def paired(code, variants, lives):
    tables = {'intact':a.archive.machine(code,True)}
    tables.update({k:a.archive.machine(z,True) for k,z in variants.items()})
    net = {k:[] for k in tables}
    alive = Counter()
    for life in lives:
        for k,t in tables.items():
            value, survived, *_ = a.play(t,(life,),9)
            net[k].append(value)
            alive[k] += survived
    return dict(net={k:sum(vs) for k,vs in net.items()},alive=dict(alive),
                against={k:v.compare([x-y for x,y in zip(net['intact'],vs,strict=True)])
                         for k,vs in net.items() if k!='intact'})


def parent():
    code=v.selected()
    options = dict(parent=v.edit(code,0,True,2,6), ablate=v.edit(code,2,True,6,2))
    return {k:paired(code,options,a.tapes(49120293,4096,hazard=h,error=e))
            for k,(h,e) in REGIMES.items()}


def survey(repeat):
    groups=targets(repeat)
    out={}
    for k,(h,e) in REGIMES.items():
        lives=tuple(a.tapes(49120292,1024,hazard=h,error=e))
        tests={}
        for i,ranked in groups.items():
            neg,code=ranked[0]
            modified,sites=weaken(code)
            result=paired(code,dict(weaker=modified),lives)
            tests[str(i)]=dict(code=code,occupants=-neg,sites=sites,**result)
        delta=[rec['against']['weaker']['total'] for rec in tests.values()]
        out[k]=dict(tests=tests,sign=r.compare(delta))
        print(k,out[k]['sign'],flush=True)
    return out


if __name__ == '__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('--repeat',action='store_true')
    cli.add_argument('--write',action='store_true')
    cli.add_argument('--parent',action='store_true')
    args=cli.parse_args()
    base=q.g.HERE/'repeat' if args.repeat else q.g.HERE
    if args.parent:
        out=parent()
        r.save(q.g.HERE/'parent.json',out,args.write)
        for k,x in out.items():
            print(k,x['net'],x['alive'],x['against']['parent'],flush=True)
    else:
        r.save(base/'benefit.json',survey(args.repeat),args.write)
