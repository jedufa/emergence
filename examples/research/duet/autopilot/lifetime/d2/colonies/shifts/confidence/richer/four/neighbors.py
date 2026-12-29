"""One-proposal mutational neighborhoods of behaviorally identical copies."""
from argparse import ArgumentParser
import csv
from . import report as f
from .. import ancestry
from ... import report as r, ledger as l, assay as a


def full(code,four):
    if not code:
        return 0
    table=l.archive.machine(code,not four)
    return int(any(a.gradient(table,k)==31 for k in a.SIGNS))


def propose(code,site):
    i,b=divmod(site,3)
    if i<8 and (int(code[i])^(1<<b)) in (2,5):
        return code
    return ancestry.flip(code,site)


def compare(code):
    # Lower rows have 24 entries immediately after the eight action fields.
    common=f.expressed(code)[:32]+code[32:]
    a.check(f.e.canonical(common,0)==f.e.canonical(f.expressed(code),0),'unequal behaviors')
    a.check(full(code,True)==full(common,True)==full(common,False)==1,'lost response')
    shared=[]
    extra=[]
    rejected=[]
    for site in range(168):
        raw=propose(code,site)
        altered=propose(common,site)
        if raw==code:
            rejected.append(site)
        a.check(f.expressed(raw)==f.expressed(altered),'masked mutant differs')
        four=full(raw,True)
        eight=full(altered,False)
        if not four:
            a.check(not eight,'loss only with four')
            shared.append(site)
        elif not eight:
            a.check(24<=site<96 and site%3==2,'unexpected source of loss')
            extra.append(site)
    return dict(code=code,common=common,rejected=rejected,shared=shared,extra=extra)


def trial(repeat):
    base=f.HERE/'repeat' if repeat else f.HERE
    other=f.q.g.HERE/'repeat' if repeat else f.q.g.HERE
    ids=f.q.g.g.REPEAT if repeat else f.q.g.g.IDS
    small=l.read(base/'ledger',ids,rich=True,four=True)
    large=l.read(other/'ledger',ids,rich=True)
    with (base/'assessment.csv').open() as source:
        counts={(int(row['pool']),int(row['states'])):int(row['carriers'])
                for row in csv.DictReader(source)}
    a.check(len(counts)==2*len(ids),'incomplete census')
    cases={}
    diff=[]
    sampled={4:[],8:[]}
    for i in ids:
        diff.append(int(counts[i,4]>128)-int(counts[i,8]>128))
        for n,b in ((4,small[i,1]),(8,large[i,1])):
            ok=full(b['draw'],n==4) if b['live'] else 0
            if ok:
                a.check(counts[i,n]>0,'draw contradicts census')
                sampled[n].append(i)
        if counts[i,4]:
            items=[(-n,code) for code,n in small[i,1]['hist'].items() if full(code,True)]
            a.check(-sum(n for n,code in items)==counts[i,4],'incomplete screen')
            cases[str(i)]=compare(min(items)[1])
    totals={key:sum(len(x[key]) for x in cases.values()) for key in ('shared','extra','rejected')}
    more=sum(bool(x['extra']) for x in cases.values())
    majors={str(n):sum(counts[i,n]>128 for i in ids) for n in (4,8)}
    return base,dict(majorities=majors,four_minus_eight=r.compare(diff),
        draws={str(k):v for k,v in sampled.items()},cases=cases,proposals=168*len(cases),
        with_extra_losses=more,**totals)


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('--repeat',action='store_true')
    cli.add_argument('--write',action='store_true')
    args=cli.parse_args()
    base,result=trial(args.repeat)
    r.save(base/'neighbors.json',result,args.write)
    print({k:v if k!='cases' else len(v) for k,v in result.items()})
