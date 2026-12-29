"""Finite two-state ceilings on the frozen informative T1 and T2 schedules."""
from argparse import ArgumentParser
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import subprocess
import tempfile

from . import audit
from .audit import require

HERE=Path(__file__).resolve().parent
OFFERS=HERE.parent/'offers.txt'


def scheduled(paths):
    extreme=0
    middle=[0]*3
    for path in paths:
        for phase,cue,_,_ in path:
            if cue:
                extreme+=1
            else:
                middle[phase]+=1
    return dict(extreme=extreme,middle=middle)


def scalar(raw):
    with tempfile.TemporaryDirectory() as work:
        exe=Path(work)/'scan'
        subprocess.run(['g++','-std=c++17','-Wall','-Werror','-O3',str(HERE/'scan.cpp'),'-o',str(exe)],
                       check=True,timeout=120)
        output=subprocess.check_output([exe],input=raw,timeout=180)
    results=[{},{}]
    width=len(audit.FIELDS)
    for line in output.splitlines():
        a,b,c,d,*scores=map(int,line.split())
        key=(a,b),(c,d)
        require(key not in results[0] and len(scores)==2*width,'duplicate or malformed table')
        results[0][key]=tuple(scores[:width])
        results[1][key]=tuple(scores[width:])
    return results,sha256(output).hexdigest()


def verify(paths,scores,keys,task):
    """Match the two replays table by table, including unreachable alleles."""
    require(set(scores)==set(product(keys,repeat=2)),'incomplete class')
    projected={}
    for table,values in audit.parallel(paths,keys):
        require(scores[table]==values,'independent score disagreement')
        code=tuple(audit.canonical(k,task) for k in table)
        require(projected.setdefault(code,values)==values,'projection changed scores')
    require(len(projected)==(72 if task==1 else 168)**2,'task row count')
    return len(projected)


def metrics(row,denominators):
    net,survived,ticks,meals,bad,extreme,*rest=row
    seen,hit=rest[:3],rest[3:]
    middle=denominators['middle']
    scheduled_extremes=denominators['extreme']
    require(0<=bad<=meals<=ticks and net==7*meals-16*bad-ticks,'physical balance')
    require(0<=survived<=128 and 0<=extreme<=ticks-sum(seen)<=scheduled_extremes,'extremes')
    require(all(0<=h<=s<=n for h,s,n in zip(hit,seen,middle,strict=True)),'middle')
    require(survived!=128 or ticks==scheduled_extremes+sum(middle),'missed offers')
    return net,min(Fraction(hit[i],middle[i]) for i in (1,2)),10*extreme>=9*scheduled_extremes


def name(key):
    return '-'.join(f'{mask}{bits:02x}' for mask,bits in key)


def witness(table,scores):
    return dict(table=name(table),rows=[audit.expanded(k) for k in table],
                counters=dict(zip(audit.FIELDS,scores[table],strict=True)))


def peak(scores,candidates,metric):
    value=max(metric(k) for k in candidates)
    tied=sorted(k for k in candidates if metric(k)==value)
    return dict(value=value,tables=list(map(name,tied)),representative=witness(tied[0],scores),
                tie_energy={name(k):scores[k][0] for k in tied})


def frontier(candidates,items):
    """Nondominated pairs, monotonically increasing energy as accuracy decreases."""
    groups={}
    for key in candidates:
        net,acc,_=items[key]
        groups.setdefault(acc,{}).setdefault(net,[]).append(key)
    out=[]
    for acc in sorted(groups,reverse=True):
        best=max(groups[acc])
        if not out or best>out[-1]['net']:
            ties=groups[acc][best]
            out.append(dict(middle=acc,net=best,tables=sorted(map(name,ties))))
    return out


def describe(scores,paths,num_classes):
    counts=scheduled(paths)
    entries={k:metrics(row,counts) for k,row in scores.items()}
    qualified={k for k,(_,_,passed) in entries.items() if passed}
    def middle(key):
        return entries[key][1]
    result=dict(scheduled=counts,tables=len(scores),projected=num_classes,eligible=len(qualified),
                best_net=peak(scores,scores,lambda k:entries[k][0]),
                best_middle=peak(scores,qualified,middle),unrestricted_middle=peak(scores,scores,middle),
                frontier=frontier(qualified,entries))
    return result,entries


def transfer(records,all_metrics):
    first,second=all_metrics
    shared={k for k in first if first[k][2] and second[k][2]}
    joint={k:min(first[k][1],second[k][1]) for k in shared}
    best=max(joint.values())
    tied=sorted(k for k,v in joint.items() if v==best)
    return dict(eligible=len(shared),value=best,tables=list(map(name,tied)),
                tie_energy={name(k):[scores[k][0] for scores in records] for k in tied},
                representative=[witness(tied[0],scores) for scores in records])


def report(file=OFFERS):
    raw=file.read_bytes()
    tasks=audit.load(raw)
    keys=audit.rows()
    scores,digest=scalar(raw)
    result=dict(offers_sha256=sha256(raw).hexdigest(),all_scores_sha256=digest)
    values=[]
    for task,(paths,records) in enumerate(zip(tasks,scores,strict=True),start=1):
        classes=verify(paths,records,keys,task)
        result[f'T{task}'],items=describe(records,paths,classes)
        values.append(items)
    result['transfer']=transfer(scores,values)
    return result


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--offers',type=Path,default=OFFERS)
    args=parser.parse_args()
    print(json.dumps(report(args.offers),default=str,indent=2,sort_keys=True))
