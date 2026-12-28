"""Reconcile the exact-lag census and action probes with the original entrants."""
from pathlib import Path
import argparse
import sys
if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[8]))
from examples.research.duet.experience.duplication.outcomes.period.paths import study as s
read,check=s.read,s.check


def verify(folder,record):
    check((folder/'identity.txt').read_text()==s.identity(),'replay inputs changed')
    ref=s.selected()
    rows=read(folder/'main.csv')
    check([(int(x['period']),x['seed']) for x in rows]==[(p,r['seed']) for p,r in ref],'inventory')
    match={(int(x['period']),x['seed']):x for x in rows}
    check(read(folder/'alt.csv')==[match[p,r['seed']] for p,r in s.selected(True)],'alternate drift')
    counts=[]
    roster=[]
    for x,(p,r) in zip(rows,ref,strict=True):
        def n(k):
            return int(x[k])
        check(x['active']==r['active'] and n('active')>0,'wrong census')
        check(0<=n('pure')<=n('impulse')<=n('reachable')<=min(n('wide'),n('heard')) and
              max(n('wide'),n('heard'))<=n('active'),'path counts')
        check(x['heard']==r['sensed'],'input presence')
        check(0<=n('gather_rest')<=n('changed_actions')<=n('different_readings')<=int(r['last']),'actions')
        if p==2:
            check(x['changed_actions']==r['replaced'],'two-phase replacement drift')
        roster.append(dict(**x,sampled=r['last'],survived=int(int(r['normal_active'])>0)))
    for p in (2,3,4):
        for result in ('all','survived','lost'):
            block=[x for x in roster if int(x['period'])==p and
                   (result=='all' or x['survived']==int(result=='survived'))]
            def total(k):
                return sum(int(x[k]) for x in block)
            def any_at(k):
                return sum(int(x[k])>0 for x in block)
            keys=('active','wide','heard','reachable','impulse','pure','sampled','different_readings',
                  'changed_actions','gather_rest')
            counts.append(dict(period=p,outcome=result,entrants=len(block),**{k:total(k) for k in keys},
                **{'worlds_'+k:any_at(k) for k in ('wide','reachable','impulse','pure','changed_actions')}))
    for name,data in [('roster.csv',roster),('summary.csv',counts)]:
        check(record or (folder/name).is_file(),'summary missing')
        s.t.a.table(folder,name,data)
    print('All',len(rows),'entrant records and',len(s.selected(True)),'alternate checks verified.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=s.HERE/'data')
    p.add_argument('--record',action='store_true')
    args=p.parse_args()
    verify(args.data,args.record)
