"""Track the fates of every original memory strand on the five unchanged fields."""
import argparse
from collections import Counter
from pathlib import Path

if __package__:
    from . import run as first, individual
else:
    import run as first
    import individual
HERE, FIELDS = first.HERE, first.FIELDS
table, w = first.table, first.w
GROUPS=['donors','other_target','other_second','earlier','other']
TIMES=[64,256,512,1024,4096,14400]
COUNTS=['copies_'+str(t) for t in TIMES]
HEADER=['field','cohort','owners','parents','parent_events','transmitted_tags',
        *[k+str(t) for t in TIMES for k in ('owners_','tags_','copies_')]]
RETAINED=['field','cohort','id','side','length','haplotype','fork_count','marked31','v31','v22','v33','direct',*COUNTS]


def customize(cu,level,directory,alternate):
    first.extend(cu,level,directory,alternate,'natural','count')


def category(row):
    if row[5]: return 'donors'
    if row[4]: return 'other_target'
    if row[3]==[-1,2,-1]: return 'other_second'
    if row[3]==[0,1,-1]: return 'earlier'
    return 'other'


def export(out,rows,digest):
    controls=first.historical()
    data=[]
    retained=[]
    backgrounds,marked=individual.fork_rows(out)
    haplotypes={}
    frequencies=Counter(g for r in backgrounds for g in r[1])
    items=iter(rows)
    for num in FIELDS:
        field=str(num)
        kind,f,*metrics=next(items)
        w.require(kind=='intact' and f==field and
                  [*metrics,digest('.'+field)]==controls[num,'intact'],'control drift')
        members={k:[] for k in GROUPS}
        for slot,row in enumerate(backgrounds):
            uid,genotype=row[:2]
            group=category(row)
            for s,(n,values) in enumerate(genotype):
                kind,f,j,a,*counts=next(items)
                w.require((kind,f,j,a)==('strand',field,str(slot),str(s)),'label order')
                direct,*copies=map(int,counts)
                w.require(len(copies)==len(TIMES) and min(direct,*copies)>=0,'incomplete label')
                w.require(all(x or not y for x,y in zip(copies,copies[1:])),'reappearing strand')
                members[group].append((uid,direct,*copies))
                if copies[-1]:
                    alleles=[values[k] if k<len(values) else 0 for k in (31,22,33)]
                    h=genotype[s]
                    label=haplotypes.setdefault(h,len(haplotypes))
                    retained.append([field,group,uid,s,n,label,frequencies[h],
                                     int((uid,s) in marked),*alleles,direct,*copies])
        for group,m in members.items():
            n=len({r[0] for r in m})
            w.require(n*2==len(m),'strand pair mismatch')
            changes=[]
            for col in range(2,2+len(TIMES)):
                changes.extend([len({r[0] for r in m if r[col]}),
                                sum(r[col]>0 for r in m),sum(r[col] for r in m)])
            data.append([field,group,n,len({r[0] for r in m if r[1]}),sum(r[1] for r in m),
                         sum(r[1]>0 for r in m),*changes])
    w.require(not list(items),'unexpected raw record')
    (out/'natural.csv').write_bytes(w.a.encode(HEADER,data))
    (out/'retained.csv').write_bytes(w.a.encode(RETAINED,retained))


def verify(data,retained,stage):
    populations={(r['field'],r['end']):int(r['population']) for r in table(stage/'flows.csv')
                 if r['arm']=='intact'}
    expected=[(str(f),g) for f in FIELDS for g in GROUPS]
    w.require([(r['field'],r['cohort']) for r in data]==expected,'cohort coverage')
    w.require(len(retained)==len({(r['field'],r['id'],r['side']) for r in retained}),
              'repeated terminal strand')
    for field in map(str,FIELDS):
        group=[r for r in data if r['field']==field]
        w.require([int(r['owners']) for r in group]==[20,117,25,14,336],'fork census')
        for r in group:
            n=int(r['owners'])
            w.require(0<=int(r['parents'])<=n and
                      int(r['parents'])<=int(r['transmitted_tags'])<=int(r['parent_events']),
                      'parent counts')
            last_owners,last_tags=n,2*n
            for t in map(str,TIMES):
                owners,tags,copies=[int(r[k+t]) for k in ('owners_','tags_','copies_')]
                w.require(0<=owners<=tags<=2*owners and tags<=copies,'cohort counts')
                w.require(owners<=last_owners and tags<=last_tags,'lost tags reappeared')
                last_owners,last_tags=owners,tags
            final=[x for x in retained if x['field']==field and x['cohort']==r['cohort']]
            w.require((owners,tags,copies)==(len({x['id'] for x in final}),len(final),
                      sum(int(x['copies_14400']) for x in final)),'terminal cohort')
        for t in map(str,TIMES):
            w.require(sum(int(r['copies_'+t]) for r in group)==2*populations[field,t],
                      'stage 3 copy balance')
    w.require(all((r['field'],r['cohort']) in expected for r in retained),'unknown terminal cohort')


def simulate(out,mode):
    rows,digest=first.execute(out,mode,customize,'natural study')
    export(out,rows,digest)


def compare_focal(out,stage):
    """Match both strands of each Stage 5 focal founder to the independent observer."""
    donors={(r['field'],int(r['slot'])):r for r in table(stage/'individual.csv')
            if r['arm']=='intact'}
    checks=0
    events={}
    for kind,field,*body in first.collect(out)[0]:
        if kind!='strand': continue
        slot,side,direct,*copies=body
        key=(field,int(slot))
        if key not in donors: continue
        r=donors[key]
        events[key]=events.get(key,0)+int(direct)
        if side==r['side']:
            w.require([direct,*copies]==[r['direct_pass'],*[r[k] for k in COUNTS]],
                      'focal strand mismatch')
            checks+=1
    w.require(checks==100 and all(events[k]==int(r['parent_events']) for k,r in donors.items()),
              'focal parent mismatch')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--replay',choices=['main','alt'])
    p.add_argument('--folder',type=Path,default=HERE/'data')
    p.add_argument('--stage',type=Path,default=HERE/'data')
    a=p.parse_args()
    if a.replay:
        simulate(a.folder,a.replay)
        compare_focal(a.folder,a.stage)
    verify(table(a.folder/'natural.csv'),table(a.folder/'retained.csv'),a.stage)
    print('Natural strand fate checks passed.')
