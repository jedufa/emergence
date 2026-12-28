"""Audit the subset table, keeping the three rerun origins paired by identity."""
from hashlib import sha256
from pathlib import Path
import argparse
import sys
if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[7]))
from examples.research.duet.experience.duplication.readings.routes import study as s
read,check=s.read,s.check


def analyze(folder,panel,record):
    identity=sha256(b''.join((s.HERE/f).read_bytes() for f in ('study.py','cuts.hpp','PROTOCOL.md'))+
                    s.r.fingerprint().encode()).hexdigest()+'\n'
    check((folder/'identity.txt').read_text()==identity,'source identity')
    controls=s.selected(panel)
    data=read(folder/'main.csv')
    check([(x['seed'],int(x['mask'])) for x in data]==[
        (r['seed'],i) for r in controls for i in range(4,10)],'subset inventory')
    selected=[r['seed'] for r in s.selected(panel,True)]
    check(read(folder/'alt.csv')==[x for k in selected for x in data if x['seed']==k],'alternate drift')
    counts=[]
    result=[]
    for row in controls:
        seed=row['seed']
        def project(k):
            return {m:row[k+'_'+m] for m in s.MEASURES}
        block=[project(k) for k in s.ORIGINAL]+[x for x in data if x['seed']==seed]
        for x in block:
            def n(k):
                return int(x[k])
            check(0<=n('active')<=512 and 1<=n('ticks')<=14400,'census')
            check(not n('active') or n('ticks')==14400,'duration')
            check(n('ticks')<=n('decisions')<=n('ticks')*512 and
                  0<=n('births')<=n('decisions') and 0<=n('altered')<=n('decisions'),'counters')
            check(all(s.a.digest.fullmatch(x[m]) for m in ('sha256','inputs_sha256')),'checksum')
            if not n('altered'):
                check(all(x[m]==block[0][m] for m in s.MEASURES),'factual drift')
        survivors={k:int(x['active']) for k,x in zip(s.LABELS,block,strict=True)}
        ordinary={k for k in s.LABELS[:8] if survivors[k]}
        check('OES' in ordinary and 'none' not in ordinary,'unexpected paired record')
        minimal=[k for k in s.LABELS[:8] if k in ordinary and
                 all(not set(other)<set(k) for other in ordinary)]
        reversals=sum(set(k)<set(t) and not survivors[t] for k in ordinary for t in s.LABELS[:8])
        result.append(dict(seed=seed,**survivors,minimal='|'.join(minimal),reversals=reversals))
    for label in s.LABELS:
        counts.append(dict(retained=label,starts=len(result),survivors=sum(x[label]>0 for x in result),
                           occupants=sum(x[label] for x in result)))
    for name,rows in [('subsets.csv',result),('summary.csv',counts)]:
        check(record or (folder/name).is_file(),'summary missing')
        s.a.table(folder,name,rows)
    print('Additional challenge ticks',sum(int(r['ticks']) for r in data))
    print('Verified all twelve originals and six additional branches each, including three alternate reruns.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=s.HERE/'data')
    p.add_argument('--panel',type=Path,default=s.r.HERE/'data')
    p.add_argument('--record',action='store_true')
    args=p.parse_args()
    analyze(args.data,args.panel,args.record)
