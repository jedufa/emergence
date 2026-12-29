"""One uniform occupant per assigned pool, preserving all empty draws."""
from argparse import ArgumentParser
import csv
from fractions import Fraction as F
import io
from . import placement as m

p=m.p
check=p.check
FLAGS=('early_keep','late_keep','choice','reward','two_losses','four_early','four_late')


def strict(table,k,length):
    # The first two signed meals are positive. Probe the common third
    # offer before observing a payoff, with no switch information supplied.
    states=[]
    for gap in (1,2):
        z=0
        for step in (0,1,2):
            if step==gap:
                for _ in range(length):
                    take,z,_=table[z][1]
                    if take:
                        return 0
            if step<2:
                take,_,z=table[z][k]
                if not take:
                    return 0
        if not table[z][k][0]:
            return 0
        states.append(z)
    def pref(z):
        return m.assay.select(table,z)
    a,b=states
    loss_a,loss_b=[table[z][k][1] for z in states]
    if pref(loss_a)!=k or pref(loss_b)!=2-k:
        return 0
    check(a!=b and loss_a!=loss_b,'distinct states')
    # Erase either distinction in the pre-loss state alone. The offer,
    # energy and action stay fixed. Only the alternative response remains.
    for source,dest in ((a,b),(b,a)):
        changed=list(table)
        changed[source]=table[dest]
        check(changed[source][k][0]==table[source][k][0] and
              pref(changed[source][k][1])==pref(table[dest][k][1]) and
              pref(changed[source][k][1])!=pref(table[source][k][1]),'loss substitution')
    if not all(pref(z)==k for z in states):
        return 1
    if not all(pref(table[z][k][2])==k for z in states):
        return 2
    if pref(table[loss_a][k][1])!=2-k:
        return 3
    return 4


def score(code):
    if not code:
        return {key:0 for key in FLAGS}
    t=p.l.archive.machine(code,True)
    three,_=m.characterize(t,'GGL')
    four,_=m.characterize(t,'LGGL')
    level=max(min(strict(t,k,n) for n in range(1,6)) for k in m.OPTIONS)
    check((level>0)==('early_keep' in three),'independent GGL screen')
    return dict(zip(FLAGS,map(int,('early_keep' in three,'late_keep' in three,
                level>=2,level>=3,level==4,'early_keep' in four,'late_keep' in four)),strict=True))


def cohort(folder,j):
    rows=[]
    for i,ends in p.read(folder,p.g.STARTS[j]):
        for arm,x in zip(p.ARMS,ends,strict=True):
            rows.append(dict(pool=i,arm=arm,live=x['live'],rank=x['rank'],code=x['draw'] or '-',
                             **score(x['draw'])))
    # Cross-check uniform draws against the independently retained
    # qualifying records, including tables with both food signs.
    seen=set()
    for b in range(4):
        with (folder/f'placement-{b}.csv').open() as f:
            for x in csv.DictReader(f):
                if x['draw']=='1':
                    label=x['direction'] if x['probe']=='GGL' else 'four_'+x['direction'].split('_')[0]
                    seen.add((int(x['pool']),x['arm'],x['code'],label))
    expected={(x['pool'],x['arm'],x['code'],k) for x in rows
              for k in ('early_keep','late_keep','four_early','four_late') if x[k]}
    check(expected==seen,'uniform draw alignment')
    return rows


def summary(rows):
    by_arm={arm:{x['pool']:x for x in rows if x['arm']==arm} for arm in p.ARMS}
    b,a=by_arm.values()
    check(b.keys()==a.keys() and 2*len(a)==len(rows),'unmatched endpoints')
    both=[i for i in a if b[i]['live'] and a[i]['live']]
    def stat(k,ids):
        left={i for i in ids if a[i][k]}
        right={i for i in ids if b[i][k]}
        return dict(n=len(ids),after=len(left),between=len(right),
                    **p.l.census.compare(left,right,len(ids)))
    return {k:dict(all=stat(k,a),both=stat(k,both)) for k in FLAGS}


def report(first=False,write=False):
    all_rows=[]
    out={'prices':{name:{history:[float(m.pay(history,g,k)) for k in (1,2)]
                         for history in ('GGG','GGL','GGLL')} for g,name in enumerate(p.ARMS)}}
    for j,key in enumerate(p.COHORTS[:1] if first else p.COHORTS):
        folder=p.g.HERE/key
        rows=cohort(folder,j)
        buf=io.StringIO()
        csvout=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
        csvout.writeheader()
        csvout.writerows(rows)
        p.g.family.r.save(folder/'draws.csv',buf.getvalue(),write)
        out[key]=summary(rows)
        all_rows.extend(rows)
    if not first:
        out['pooled']=summary(all_rows)
        x=out['repeat']['early_keep']['all']
        out['repeat_pass']=(10*(x['after']-x['between'])>=x['n'] and x['p']<.05)
        p.g.family.r.save(p.g.HERE/'draws.json',out,write)
    return out


if __name__=='__main__':
    a=ArgumentParser(description=__doc__)
    a.add_argument('--first',action='store_true')
    a.add_argument('--write',action='store_true')
    values=report(**vars(a.parse_args()))
    for key in p.COHORTS:
        if key in values:
            print(key,{k:(d['all']['after'],d['all']['between']) for k,d in values[key].items()})
