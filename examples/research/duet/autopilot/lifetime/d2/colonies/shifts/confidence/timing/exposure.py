"""Reconcile natural opportunities from all births in a fixed sample."""
from argparse import ArgumentParser
from collections import Counter
import csv
from functools import lru_cache
from hashlib import sha256
import io
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from . import living as a

p,g,check=a.p,a.g,a.check
FIELDS=['gate','genome','strict',*a.FIELDS]
GENERATOR_VERSION=1


def selected(j):
    start=g.STARTS[j]
    return sorted(range(start,start+g.N),
                  key=lambda i:sha256(f'all-births-v1/{i}'.encode()).digest())[:16]


def driver(alt=False):
    source=a.driver(alt)
    for old,new in [
        ('number=0,gap=0,length=0;', 'number=0,gap=0,length=0,food=0;'),
        ('bool selected=gate==1 && child.g.text()==target;', 'bool selected=true;'),
        ('if(!grab || cue!=target_sign', 'if(!m.number) m.food=cue;\n                    if(!grab || cue!=m.food'),
        ('std::cerr<<"h "<<m.id', 'std::cerr<<"h "<<x.g.text()<<\' \'<<m.id'),
        ('if(gate==1) std::cerr<<"total "', 'std::cerr<<"total "'),
        ('std::string target; int target_sign;', ''),
        ('''if(argc!=5) return 1;
    target=argv[3]; target_sign=std::stoi(argv[4]);''','if(argc!=3) return 1;')]:
        source=g.edit(source,old,new)
    return source


@lru_cache(maxsize=4096)
def qualify(code,food):
    t=p.l.archive.machine(code,True)
    return int(all(a.d.strict(t,food+1,n)==4 for n in range(1,6)))


def parse(text,pool):
    ends=[]
    events={}
    for line in text.splitlines():
        typ,*values=line.split()
        if typ=='total':
            first,last=map(int,values)
            check(first==last and len(ends)<2,'all newborns')
            ends.append(first)
        elif typ=='h':
            code=values[0]
            key=(len(ends),int(values[1]))
            check(len(values)==11 and key not in events,'duplicate history')
            events[key]=[len(ends),code,qualify(code,int(values[4])),pool,*map(int,values[1:])]
        elif typ=='n':
            key=(len(ends),int(values[0]))
            check(key in events and len(events[key])==14 and len(values)==5,'unmatched readout')
            events[key].extend(map(int,values[1:]))
        else:
            raise ValueError('record')
    check(len(ends)==2,'complete arms')
    return ends,[row if len(row)==18 else row+['']*4 for row in events.values()]


def ref(folder,pool):
    raw=(folder/f'{pool-pool%32}.txt').read_bytes().splitlines(keepends=True)
    data=b''.join(line for line in raw if line.startswith((f'{pool} '.encode(),f'b {pool} '.encode())))
    check(len(data.splitlines())==9,'ledger slice')
    ends=[p.branch(line.decode('ascii'),gate) for gate,line in
          enumerate(data.splitlines()[5::3])]
    return data,[x['born'] for x in ends]


def replay(j,write):
    folder=g.HERE/p.COHORTS[j]
    dest=folder/'exposure'
    if write:
        dest.mkdir(exist_ok=True)
    with TemporaryDirectory() as work:
        source=Path(work)/'observe.cpp'
        source.write_text(driver(bool(j)))
        exe=g.BASE.build(source.parent,bool(j),source)
        for pool in selected(j):
            trial=subprocess.run([exe,str(pool),str(pool+1)],capture_output=True,check=True)
            data,counts=ref(folder,pool)
            check(trial.stdout==data,'ledger replay')
            ends,rows=parse(trial.stderr.decode('ascii'),pool)
            check(ends==counts,'total births')
            buf=io.StringIO()
            w=csv.writer(buf,lineterminator='\n')
            w.writerow(FIELDS)
            w.writerows(rows)
            g.family.r.save(dest/f'{pool}.csv',buf.getvalue(),write)
            print(pool,counts,len(rows),flush=True)


def inspect(path,pool,counts):
    out={}
    keys=set()
    with path.open(newline='') as f:
        data=csv.reader(f)
        check(next(data)==FIELDS,'header')
        for row in data:
            gate=int(row[0])
            code=row[1]
            strict=int(row[2])
            x=[int(v) if v else '' for v in row[3:]]
            key=gate,x[1]
            check(gate in (0,1) and len(row)==18 and x[0]==pool and key not in keys and
                  1<=x[1]<=counts[gate] and 0<x[2]<x[7]<=262144,'alignment')
            keys.add(key)
            check(strict==qualify(code,x[4]),'strict response')
            payments=a.score(x,code,x[4],strict)
            label='early' if x[5]==1 else 'late'
            for group in ('all','strict' if strict else 'outside'):
                rec=out.setdefault((gate,group,label),Counter())
                rec.update(payments)
                rec['histories']+=1
    return out


def describe(rows):
    totals=Counter()
    for c in rows:
        totals.update(c)
    check(totals['signed']+totals['blank']+totals['unreached']==totals['histories'],'denominator')
    offers=totals['signed']
    measures={}
    for k in a.LABELS[1:]:
        d=[(r['actual']-r[k])/r['signed'] for r in rows if r['signed']]
        measures[k]=dict(positive=sum(x>0 for x in d),negative=sum(x<0 for x in d),
                         ties=d.count(0),absent=len(rows)-len(d),equal_pool=sum(d)/len(d) if d else None,
                         per_offer=(totals['actual']-totals[k])/offers if offers else None)
    return dict(counts=dict(totals),same_food=totals['good']/offers if offers else None,
                contrasts=measures)


def report(j,write=False):
    folder=g.HERE/p.COHORTS[j]
    dest=folder/'exposure'
    pools=selected(j)
    check(set(dest.glob('*.csv'))=={dest/f'{i}.csv' for i in pools},'assignment files')
    by_pool={}
    receipts={}
    for pool in pools:
        source=dest/f'{pool}.csv'
        data,counts=ref(folder,pool)
        by_pool[pool]=inspect(source,pool,counts)
        receipts[str(pool)]=dict(births=counts,ledger=sha256(data).hexdigest(),
                                 histories=sha256(source.read_bytes()).hexdigest())
    out=dict(receipts=receipts)
    for gate,arm in enumerate(p.ARMS):
        out[arm]={}
        for group in ('all','strict','outside'):
            early=[row.get((gate,group,'early'),Counter()) for row in by_pool.values()]
            late=[row.get((gate,group,'late'),Counter()) for row in by_pool.values()]
            combined=[Counter(x) for x in early]
            for x,y in zip(combined,late,strict=True):
                x.update(y)
            out[arm][group]=dict(early=describe(early),late=describe(late),all=describe(combined),
                                 both=sum(bool(x['signed'] and y['signed']) for x,y in
                                          zip(early,late,strict=True)))
    g.family.r.save(folder/'exposure.json',out,write)
    return out


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--repeat',action='store_true')
    parser.add_argument('--replay',action='store_true')
    parser.add_argument('--write',action='store_true')
    args=parser.parse_args()
    idx=int(args.repeat)
    if args.replay:
        replay(idx,args.write)
    res=report(idx,args.write)
    for arm in p.ARMS:
        rec=res[arm]['strict']
        print(arm,rec['both'],rec['all']['counts'],rec['early']['same_food'],
              rec['late']['same_food'],flush=True)
