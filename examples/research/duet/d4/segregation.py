"""Enumerate the four legal strand choices on recorded noncarrier matings only."""
import argparse
from collections import Counter
from pathlib import Path
from struct import Struct

from engine.tw_rngv2.philox import philox4x32_10
from . import audit, origins, run as r

HERE = r.HERE/'data/origins'
FAMILIES = origins.FAMILIES
HEAD, EVENT = Struct('<7I'),Struct('<III8b22b22b')
FIRST = ('possible','chosen','acquired','retained')
TOTALS = ('matings','chosen','acquired','retained','gained','lost')
BINS = tuple(f'choices{i}' for i in range(5))


def kind(a,b):
    # Seven loci suffice. Absent rows have zero-padded alleles on their strand.
    if a[9]+b[9] or a[21]+b[21]:
        return 0
    x,y = a[0]+b[0],a[10]+b[10]
    if x*y*(a[19]+b[19])>=0:
        return 0
    return 2 if y*(a[17]+b[17]-a[12]-b[12])>0 else 1


def choices(a,b):
    # Bit zero selects the first parent's strand and bit one the second's.
    # Preserve multiplicity even for two identical parental strands.
    return tuple(kind(a[i&1],b[i>>1])==2 for i in range(4))


def bits(seed,tick,child):
    """Expand the epoch-three key and strand-selection address independently."""
    def rol(x,n):
        return ((x<<n)|(x>>(32-n)))&0xffffffff
    t = tick-1
    x = seed ^ (1<<13) ^ rol(t,3) ^ 0x9e3779ba
    y = rol(seed,11) ^ (1<<19) ^ rol(t,9) ^ 0xbb67ae85
    x = (x+rol(y,15)) & 0xffffffff
    y ^= rol(x,21)
    x = (x+rol(y,9)) & 0xffffffff
    domain = 0x71cf02
    a,b,c,d = philox4x32_10((child,rol(domain,7),domain,rol(child,13)),(x,y))
    return (a^b^c^d)&3


def note(bucket,t,chosen,acquired):
    retained = chosen and acquired
    bucket.update(matings=1,chosen=int(chosen),acquired=int(acquired),retained=int(retained),
                  gained=int(acquired and not chosen),lost=int(chosen and not acquired))
    for k,seen in zip(FIRST,(True,chosen,acquired,retained)):
        if seen and not bucket['first_'+k]:
            bucket['first_'+k] = t


def analyze(path,tag,seed):
    empty = (0,)*22
    live = {i:(empty,empty) for i in range(1,257)}
    by_count = [Counter() for _ in range(5)]
    phases,interval = [],Counter()
    parent_counts = Counter()
    with path.open('rb') as f:
        for tick in range(1,57601):
            t,n,_,_,_,births,deaths = HEAD.unpack(f.read(HEAD.size))
            r.require(t==tick and n==len(live)+births-deaths,'population balance')
            newborns = {}
            for _ in range(births):
                v = EVENT.unpack(f.read(EVENT.size))
                child,a,b,draw,ka,kb,_,kc = v[:8]
                first,second = live[a],live[b]
                strands = newborns[child] = (v[11:33],v[33:])
                r.require(a!=b and (ka,kb,kc)==(kind(*first),kind(*second),kind(*strands)),
                          'parent or child phenotype')
                if ka==2 or kb==2:
                    continue
                r.require(draw==bits(seed,t,child),'strand transmission')
                options = choices(first,second)
                count,chosen,acquired = sum(options),options[draw],kc==2
                note(by_count[count],tick,chosen,acquired)
                note(interval,tick,chosen,acquired)
                interval[BINS[count]] += 1
                parent_counts[min(ka,kb),max(ka,kb),kc,'births'] += 1
                parent_counts[min(ka,kb),max(ka,kb),kc,'transmitted_carrier'] += chosen
            for uid, in Struct('<I').iter_unpack(f.read(4*deaths)):
                del live[uid]
            live.update(newborns)
            r.require(len(live)==n,'roster')
            if not t%2400:
                phases.append(dict(cohort=tag,tick=t,**{k:interval[k] for k in (*BINS,*TOTALS)}))
                interval.clear()
        r.require(not f.read(1),'trailing pedigree')
    for row in audit.rows(HERE/'parents.csv'):
        if row['cohort']==tag and row['upper']!='2':
            key = tuple(int(row[k]) for k in ('lower','upper','child'))
            for field in ('births','transmitted_carrier'):
                r.require(int(row[field])==parent_counts[(*key,field)],'original phenotype table')
    return [dict(cohort=tag,choices=i,**{k:x[k] for k in TOTALS},
                 **{'first_'+k:0 if not i and k=='possible' else x['first_'+k] for k in FIRST})
            for i,x in enumerate(by_count)],phases


def validate(x):
    r.require(min(x.values())>=0 and x['chosen']==x['retained']+x['lost']
              and x['acquired']==x['retained']+x['gained']
              and x['chosen']+x['gained']<=x['matings'],'acquisition partition')


def summarize(rows,phases,source,parents):
    r.require([x['choices'] for x in rows]==list(range(5)) and
              [x['tick'] for x in phases]==list(range(2400,57601,2400)),'coverage')
    for x in rows:
        validate(x)
        n = x['choices']
        r.require((n or not x['chosen']) and (n<4 or x['chosen']==x['matings']),'impossible draw')
        for k in FIRST:
            tick = x['first_'+k]
            r.require(0<=tick<=57600 and bool(tick)==bool(x['matings']*n if k=='possible' else x[k])
                      and (not tick or x['first_possible']<=tick),'first timing')
        r.require(sum(y[BINS[n]] for y in phases)==x['matings'],'time bins')
    for x in phases:
        validate(x)
        r.require(sum(x[k] for k in BINS)==x['matings'] and
                  x['choices4']<=x['chosen']<=x['matings']-x['choices0'],'phase ledger')
    totals = {k:sum(x[k] for x in rows) for k in TOTALS}
    r.require(all(sum(x[k] for x in phases)==totals[k] for k in TOTALS),'cross-table totals')
    r.require(totals['acquired']==source['acquisitions'] and
              totals['retained']==source['transmitted_acquisitions'] and
              totals['matings']==sum(int(x['births']) for x in parents) and
              totals['chosen']==sum(int(x['transmitted_carrier']) for x in parents),'origins join')
    first = {}
    for k in FIRST:
        first[k] = min((x['first_'+k] for x in rows if x['first_'+k] and
                        (k!='possible' or x['choices'])),default=0)
        boundary = next((x['tick'] for x in phases if
                         (x['matings']>x['choices0'] if k=='possible' else x[k])),0)
        r.require((not boundary and not first[k]) or boundary-2400<first[k]<=boundary,
                  'first phase')
    r.require(first['acquired']==source['first'],'first carrier timing')
    possible = totals['matings']-rows[0]['matings']
    expected = sum(x['choices']*x['matings'] for x in rows)/4
    return dict(**totals,distribution=[x['matings'] for x in rows],possible=possible,
                missed=possible-totals['chosen'],expected=expected,
                chosen_minus_expected=totals['chosen']-expected,first=first,
                acquired_minus_possible=first['acquired']-first['possible'] if first['possible'] else None)


def source():
    panels = origins.check(HERE)
    receipt = r.assist.load(HERE/'receipt.json')
    return panels,dict(parent=r.digest(HERE/'receipt.json'),traces=receipt['alt']['traces'],
                       driver=r.digest(Path(__file__)))


def check(folder):
    panels,rec = source()
    rows,phases = {},{}
    for table,destination,cols,n in [('choices',rows,('choices',*TOTALS,*('first_'+k for k in FIRST)),5),
                                      ('development',phases,('tick',*BINS,*TOTALS),24)]:
        file = folder/(table+'.csv')
        rec[table] = r.digest(file)
        cells = audit.rows(file)
        r.require([x['cohort'] for x in cells]==[k for k in FAMILIES for _ in range(n)]
                  and all(list(x)==['cohort',*cols] for x in cells),'allocation')
        for tag in FAMILIES:
            destination[tag] = [{k:int(x[k]) for k in cols} for x in cells if x['cohort']==tag]
    r.require(rec==r.assist.load(folder/'receipt.json'),'source identity')
    parents = audit.rows(HERE/'parents.csv')
    return {tag:summarize(rows[tag],phases[tag],panels[tag],
                          [x for x in parents if x['cohort']==tag and x['upper']!='2']) for tag in FAMILIES}


def run(parent,out):
    r.require(not out.is_relative_to(r.REPO),'external directory required')
    _,rec = source()
    rows,phases = [],[]
    for tag,seed in FAMILIES.items():
        path = parent/'private/alt'/tag/'events'
        r.require(r.digest(path)==rec['traces'][tag],'private record identity')
        a,b = analyze(path,tag,int(seed))
        r.require(r.digest(path)==rec['traces'][tag],'private record changed')
        rows.extend(a)
        phases.extend(b)
    out.mkdir(parents=True)
    for k,x in [('choices',rows),('development',phases)]:
        file = out/(k+'.csv')
        r.table(file,x)
        rec[k] = r.digest(file)
    r.emit(out/'receipt.json',rec)
    r.emit(out/'summary.json',check(out))


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('source',type=Path)
    cli.add_argument('out',type=Path,nargs='?')
    cli.add_argument('--verify',action='store_true')
    a = cli.parse_args()
    if a.verify:
        r.require(a.out is None and check(a.source)==r.assist.load(a.source/'summary.json'),'summary drift')
    elif a.out:
        run(a.source.resolve(),a.out.resolve())
    else:
        cli.error('external output required')
