"""Paired length-distribution intervention with three, six and nine assessed separately."""
from argparse import ArgumentParser
import csv
from collections import Counter
import json
from pathlib import Path
from .generate import g, r, IDS, HERE
from ..cycles import study as c
from ...census import check

a=r.a
FIELDS='present three functional exact_carriers exact_draw births decisions deaths displaced correct reached energy survival seen3 seen6 seen9 hit3 hit6 hit9'.split()


def conditional(machine,panel):
    result=Counter()
    for tape in panel:
        count=state=0
        energy=64
        for cue,good,first in tape:
            take,miss,hit=machine[state][1+cue]
            energy+=take*(7 if good else -9)-1
            if first:
                check(count in (3,6,9),'duration drift')
                result['seen'+str(count)]+=1
                result['hit'+str(count)]+=int(take==good)
            state=hit if good and take else miss
            if energy<=0:
                break
            count=0 if cue else count+1
    return result


def group(records,grid):
    batch=[(i,1,records[i,0,1,g.CUTS[-1]]['draw']) for i in IDS
           if records[i,0,1,g.CUTS[-1]]['live']]
    tests,h,z=c.score(batch,grid)
    rows={}
    for i in IDS:
        end=records[i,0,1,g.CUTS[-1]]
        row=rows[i]=dict.fromkeys(FIELDS,0)
        row.update(births=end['born'],decisions=end['choices'],deaths=end['died'],
                   displaced=end['replaced'])
        if end['live']:
            x=tests[i,1]
            row.update(present=1,three=x['three'],functional=x['functional'],
                       exact_carriers=sum(n for v,n in end['hist'].items() if a.exact(v)),
                       exact_draw=int(a.exact(end['draw'])),correct=x['correct3'],
                       reached=x['returns3'],energy=x['energy3'],survival=x['survival3'])
            row.update(conditional(a.d.machine(end['draw'],1),grid[3]))
            check(row['correct']==sum(row['hit'+s] for s in '369') and
                  row['reached']==sum(row['seen'+s] for s in '369'),'independent replay')
    sums={k:sum(r[k] for r in rows.values()) for k in FIELDS}
    return rows,dict(totals=sums,carrier_pools=[i for i,v in rows.items() if v['exact_carriers']],
                     inputs=h,scores=z)


def compare(original,changed):
    results={}
    for key in FIELDS:
        values=[changed[i][key]-original[i][key] for i in IDS]
        results[key]=dict(a.d.diff(values),minimum=min(values),maximum=max(values))
    return results


def report(before,after,save):
    warm,base,h=a.d.read(before,r.IDS,g.CASES,g.CUTS)
    initial,extra,z=a.d.read(after,IDS,((0,1),),g.CUTS)
    check(all(warm[key]==row for key,row in initial.items()),'unmatched warmup')
    check(all(base[i,0,1,cut]['initial']==extra[i,0,1,cut]['initial']
              for i in IDS for cut in g.CUTS),'unequal start')
    grid=c.tapes(52418833)
    primary,left=group(base,grid)
    new,right=group(extra,grid)
    matches=compare(primary,new)
    if save:
        with save.open('x') as out:
            w=csv.writer(out,lineterminator='\n')
            w.writerow(['pool','included',*FIELDS])
            for i in IDS:
                for j,rows in enumerate([primary,new]):
                    w.writerow([i,j]+[rows[i][k] for k in FIELDS])
    return dict(assigned=len(IDS),before=h,after=z,original=left,coverage=right,
                contrasts=matches)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('original',type=Path)
    p.add_argument('new',type=Path)
    p.add_argument('--save',type=Path)
    x=p.parse_args()
    print(json.dumps(report(x.original,x.new,x.save),indent=2,sort_keys=True))
