"""Verify retained field transfers and report within-origin outcomes."""
from pathlib import Path
import argparse
import sys
if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[8]))
from examples.research.duet.experience.duplication.outcomes.period.fields import study as s
read,check=s.read,s.check


def verify(folder,record):
    check((folder/'identity.txt').read_text()==s.identity(),'source identity')
    rows=read(folder/'main.csv')
    def roster(alt):
        return [(p,x) for p in (3,4) for x in s.selected(s.t.HERE/f'data{p}',p,alt)]
    expected=roster(False)
    check([(int(x['period']),x['seed'],int(x['field']),int(x['lag'])) for x in rows]==[
        (p,ref['seed'],f,k) for p,ref in expected for f in s.FIELDS for k in s.LAGS],'assigned inventory')
    selected=roster(True)
    check(read(folder/'alt.csv')==[x for p,ref in selected for x in rows
                                  if int(x['period'])==p and ref['seed']==x['seed']],'alternate replay')
    check(len(set(s.FIELDS))==3 and not set(s.FIELDS).intersection(s.t.r.ORIGINS),'field keys')
    for row in rows:
        def n(k):
            return int(row[k])
        check(0<=n('active')<=512 and 1<=n('ticks')<=14400 and (not n('active') or n('ticks')==14400),
              'timing')
        check(n('ticks')<=n('decisions')<=n('ticks')*512 and
              0<=n('good')+n('bad')<=n('decisions') and 0<=n('altered')<=n('decisions'),'counts')
        check(n('earned')>=n('good') and n('lost')>=n('bad') and
              (n('lag')!=0 or not n('altered')),'intake or control')
        check(all(s.t.a.digest.fullmatch(row[k]) for k in ('sha256','inputs_sha256')),'digest')
        if not n('altered') and n('lag'):
            factual,=[x for x in rows if x['lag']=='0' and all(x[k]==row[k] for k in ('period','field','seed'))]
            check(all(row[k]==factual[k] for k in row if k!='lag'),'unmodified branch drift')
    summary=[]
    for p,r in expected:
        subset=[x for x in rows if int(x['period'])==p and r['seed']==x['seed']]
        result=dict(period=p,seed=r['seed'],original_survivors=r['normal_active'],fields=len(s.FIELDS))
        for lag in s.LAGS:
            group=[x for x in subset if int(x['lag'])==lag]
            result['lag'+str(lag) if lag else 'intact']=sum(int(x['active'])>0 for x in group)
        summary.append(result)
    check(record or (folder/'summary.csv').is_file(),'summary missing')
    s.t.a.table(folder,'summary.csv',summary)
    print('Additional challenge ticks',sum(int(x['ticks']) for x in rows))
    print('All 96 branches and 36 alternate checks verified.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=s.HERE/'data')
    p.add_argument('--record',action='store_true')
    args=p.parse_args()
    verify(args.data,args.record)
