"""Probe the same signed history with different positions of one pause."""
from argparse import ArgumentParser
from collections import Counter
import csv
from fractions import Fraction as F
import io
from itertools import product
from pathlib import Path
from . import populations as p
from .. import assay

FOODS=('A','B')
OPTIONS=(0,2)
PATTERNS=list(product(OPTIONS,repeat=4))
LABELS=('eligible','selective','early_keep','late_keep','both_keep','both_switch')
SIGNS=('A','B')
check=p.check


def update(prior,gate,gap,event):
    """Probability that the target food is currently good, given a meal."""
    risk=(F(0),F(5,32))[gate] if gap else (F(5,128),F(0))[gate]
    prior+=risk*(1-2*prior)
    if event=='.':
        return prior
    check(event in ('G','L'),'outcome')
    odds=F(7) if event=='G' else F(1,7)
    return prior*odds/(prior*odds+1-prior)


def pay(sequence,gate,gap_position):
    x=F(1,2)
    for i,event in enumerate(sequence):
        x=update(x,gate,i==gap_position,event)
    return F(1,8)+F(3,4)*update(x,gate,False,'.')


def observer():
    return {name:{k:[float(pay(k,gate,j)) for j in (1,len(k)-1)] for k in ('GGL','LGGL')}
            for gate,name in enumerate(p.ARMS)}


def state(table,cues,rises,pos,length):
    z=0
    for i,k in enumerate(cues):
        if pos==i:
            for _ in range(length):
                take,z,_=table[z][1]
                if take:
                    return None
        row=table[z][k]
        if not row[0]:
            return None
        z=row[1+rises[i]]
    return z


def probe(table,cues,rises,target,length):
    early=state(table,cues,rises,1,length)
    late=state(table,cues,rises,len(cues)-1,length)
    if early is None or late is None:
        return 0
    a,b=assay.select(table,early),assay.select(table,late)
    if a is None or b is None:
        return 1
    if a==b:
        return 4 if a==target else 5
    return 2 if a==target else 3


def sequences(kind):
    if kind=='GGL':
        for k in OPTIONS:
            yield (k,k,k),(1,1,0),k
    else:
        for cues in PATTERNS:
            rises=tuple(int((k==0)==(v=='G')) for k,v in zip(cues,'LGGL',strict=True))
            yield cues,rises,0


def characterize(table,kind):
    flags=set()
    found={}
    for cues,rises,target in sequences(kind):
        # The first cue is always gathered. Offers may not be forced.
        if not table[0][cues[0]][0]:
            continue
        vector=tuple(probe(table,cues,rises,target,i) for i in range(1,6))
        for i,v in enumerate(vector,1):
            if v:
                flags.add('eligible_'+str(i))
            if v>=2:
                flags.add('selective_'+str(i))
                flags.add(LABELS[v]+'_'+str(i))
        if min(vector):
            flags.add('eligible')
        if min(vector)>=2:
            flags.add('selective')
            if len(set(vector))==1:
                key=LABELS[vector[0]]
                flags.add(key)
                if vector[0] in (2,3) and key not in found:
                    found[key]=(''.join('AB'[v//2] for v in cues),''.join('LG'[v] for v in rises))
    return flags,found


def adjusted(w,gate,gap):
    """Observer probability for the *old* behavioral witness, after its shared loss."""
    out=[]
    for arm in ('strong','weak'):
        x=F(1,2)
        wait=False
        for cue,event in zip(w['cues'],w[arm],strict=True):
            if not cue:
                check(event in ('.','L'),'impossible blank gain')
                wait=True
                continue
            if cue!=w['sign'] and event!='.':
                event='G' if event=='L' else 'L'
            x=update(x,gate,wait,event)
            wait=False
        x=update(x,gate,gap,'L')
        out.append(F(1,8)+F(3,4)*update(x,gate,False,'.'))
    return tuple(out)


def recalibrate(folder):
    c=Counter()
    pools={k:set() for k in p.ARMS}
    with (folder/'hits.csv').open() as f:
        for row in csv.DictReader(f):
            if int(row['level'])<2:
                continue
            w=p.pauses.order.search(row['code'])
            arm=row['arm']
            for gap in (False,True):
                if gap and row['level']!='3':
                    continue
                x,y=adjusted(w,p.ARMS.index(arm),gap)
                k=arm+('_delayed_' if gap else '_immediate_')
                c[k+'total']+=1
                c[k+'separated']+=x>y
                c[k+'equal']+=x==y
                c[k+'opposite']+=x<F(1,2)<y
                c[k+'aligned']+=x>F(1,2)>y
                if x>F(1,2)>y and gap:
                    pools[arm].add(row['pool'])
    return dict(records=dict(c),delayed_aligned_pools={k:len(v) for k,v in pools.items()})


def analyze(folder,j):
    data=io.StringIO()
    out=csv.writer(data,lineterminator='\n')
    out.writerow(['pool','arm','probe','direction','occupants','draw','code','foods','meals'])
    summary={}
    for i,ends in p.read(folder,p.g.STARTS[j]):
        for arm,x in zip(p.ARMS,ends,strict=True):
            for kind in ('GGL','LGGL'):
                hits=set()
                for code,n in x['hist'].items():
                    flags,found=characterize(p.l.archive.machine(code,True),kind)
                    hits.update(flags)
                    for key,(foods,meals) in found.items():
                        out.writerow([i,arm,kind,key,n,int(code==x['draw']),code,foods,meals])
                summary[i,arm,kind]=hits
    return summary,data.getvalue()


def compare(records):
    out={}
    for kind in ('GGL','LGGL'):
        arms={arm:Counter(k for (i,key,probe),flags in records.items()
                          if arm==key and probe==kind for k in flags) for arm in p.ARMS}
        sets={arm:{i for (i,key,probe),flags in records.items()
                   if arm==key and probe==kind and 'early_keep' in flags} for arm in p.ARMS}
        n=len(records)//4
        out[kind]=dict(assigned=n,by_arm={arm:dict(v) for arm,v in arms.items()},
                       early_keep_after_minus_between=p.l.census.compare(sets['after'],sets['between'],n))
    return out


def save_parts(folder,j,table,write):
    header,*body=table.splitlines(keepends=True)
    by_pool=[[] for _ in range(4)]
    for row in body:
        index=(int(row.split(',',1)[0])-p.g.STARTS[j])//128
        check(0<=index<4,'unexpected pool')
        by_pool[index].append(row)
    check([x for chunk in by_pool for x in chunk]==body,'order')
    for index,chunk in enumerate(by_pool):
        p.g.family.r.save(folder/f'placement-{index}.csv',header+''.join(chunk),write)


def report(write=False,first=False,root=p.g.HERE):
    results={'observer':observer()}
    records={}
    for j,key in enumerate(p.COHORTS[:1] if first else p.COHORTS):
        folder=root/key
        new,table=analyze(folder,j)
        check(not (set(new)&set(records)),'overlap')
        records.update(new)
        results[key]=dict(**compare(new),old_witnesses=recalibrate(folder))
        save_parts(folder,j,table,write)
        p.g.family.r.save(folder/'placement.json',results[key],write)
    if not first:
        results['pooled']=compare(records)
        p.g.family.r.save(root/'placement.json',results,write)
    return results


if __name__=='__main__':
    a=ArgumentParser(description=__doc__)
    a.add_argument('--write',action='store_true')
    a.add_argument('--first',action='store_true')
    x=report(**vars(a.parse_args()))
    for key in ('first','repeat','pooled'):
        if key in x:
            print(key,[(k,x[key][k]['early_keep_after_minus_between']) for k in ('GGL','LGGL')])
