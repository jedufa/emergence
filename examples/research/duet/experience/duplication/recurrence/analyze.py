"""Recompute the paired survival comparisons and replay each first lag-seven witness."""
import argparse
from pathlib import Path
import sys
if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[6]))
from examples.research.duet.experience.duplication.recurrence import run as r
from examples.research.duet.experience.duplication.relative import analyze as a

read,check=a.read,a.check


def sign(v):
    return int(v>0)-int(v<0)


def witness(row,e):
    def vec(k):
        return list(map(int,e[k].split()))
    check(list(e)==r.WITNESS and row['seed']==e['seed'] and e['decision']==row['first_delta'],
          'witness provenance')
    check(int(e['age'])>=7 and 0<=int(e['slot'])<512 and int(e['agent'])>0,'witness identity')
    strands=[vec(k+'_strand') for k in ('first','second')]
    offsets=[i*(i+9) for i in range(7)]
    check(all(len(s) in offsets and all(-3<=v<=3 for v in s) for s in strands),'strand shape')
    n=offsets.index(max(map(len,strands)))
    def allele(k):
        return sum(s[k] for s in strands if k<len(s))
    sensors=[sign(allele(offsets[i])) for i in range(n)]
    links=[[sign(allele(offsets[i]+9+2*j)) for j in range(i+1)] for i in range(n)]
    check(any(w[-1] for w in links),'no feedback')
    history=vec('oldest_first')
    native=vec('native_scores')
    check(len(history)==7 and history[0]!=history[1] and len(native)==7 and n>0,'missing contrast')
    for test,action in (('factual','actual'),('altered','alternative')):
        h=vec('prefix')
        check(len(h)==n and all(abs(v)<=1023 for v in h),'prefix')
        inputs=history.copy()
        if test=='altered':
            inputs[0]=inputs[1]
        for x in inputs:
            # Synchronous update. All source values come from the preceding tick.
            h=[min(1023,max(-1023,sensors[i]*x+sum(v*h[j] for j,v in enumerate(links[i]))))
               for i in range(n)]
        adj=[int(e['gain'])*sum(sign(v)*allele(offsets[i]+2+k) for i,v in enumerate(h))
             for k in range(7)]
        check(h==vec(test+'_hidden') and adj==vec(test+'_adjustments'),'hidden state or vote')
        scores=[x+y for x,y in zip(adj,native)]
        check(scores.index(max(scores))==int(e[action]),'action drift')
    check(e['actual']!=e['alternative'],'identical winners')


def validate(folder,comparison):
    old=a.validate(comparison)['copy']
    by_seed={int(x['seed']):x for x in old}
    controls=read(folder/'control-main.csv')
    check(controls==read(folder/'control-alt.csv') and [int(x['seed']) for x in controls]==r.CONTROL,
          'archive coverage')
    for row in controls:
        r.check_archive(row)
    anchors=read(folder/'copy.csv')
    check([int(x['seed']) for x in anchors]==r.selections(old),'copy subset')
    for row in anchors:
        check(row['arm']=='copy' and not int(row['hidden_delta']) and
              all(row[k+'_sha256']==row['normal_sha256'] for k in ('off','seventh','reset')),
              'silent self changed result')
        check(all(row[k]==by_seed[int(row['seed'])][k] for k in [*r.RECHECK,'probes','changes']),
              'different copy control')
    panel=read(folder/'panel.csv')
    check(list(panel[0])==r.HEADER and [int(x['seed']) for x in panel]==r.ORIGINS,'assignment')
    lookup={int(x['seed']):x for x in panel}
    sel=r.selections(panel)
    check(read(folder/'alternate.csv')==[lookup[k] for k in sel],'alternate drift')
    records=read(folder/'witnesses.csv')
    check([e['seed'] for e in records]==[x['seed'] for x in panel if int(x['action_delta'])],
          'witness coverage')
    events={int(e['seed']):e for e in records}
    check(read(folder/'alternate-witnesses.csv')==[events[k] for k in sel if k in events],
          'alternate witness drift')
    for e in records:
        witness(lookup[int(e['seed'])],e)
    for row in panel:
        a.check_world(row,r.OUTCOMES)
        def x(k):
            return int(row[k])
        check(row['arm']=='self' and 0<=x('diagonal_copies')<=x('eligible'),'copy rules')
        check(0<=x('connected')<=x('active') and
              x('connected')<=x('positive')+x('negative')<=x('width'),'self counts')
        check(0<=x('checks')<=x('replay_checks')<=x('decisions'),'replay')
        check(0<=x('gather_rest')<=x('action_delta')<=x('score_delta')<=x('hidden_delta')<=
              x('eligible_lag7')-x('no_loop')<=x('eligible_lag7')<=x('sampled')<=x('replay_checks'),
              'seventh lag')
        check(0<=x('late_actions')<=min(x('late'),x('action_delta')) and
              x('late')<=x('eligible_lag7'),'late switches')
        check(bool(x('first_delta'))==bool(x('action_delta')) and 0<=x('first_delta')<=x('ticks'),
              'first switch')
        for k in ['entry',*r.OUTCOMES]:
            check(a.digest.fullmatch(row[k+'_prior_sha256']),'missing hidden history')
        for k in r.OUTCOMES[1:]:
            if not x(k+'_altered'):
                check(row[k+'_prior_sha256']==row['normal_prior_sha256'],'unmodified history drift')
    return old,panel


def analyze(folder,comparison):
    old,panel=validate(folder,comparison)
    def count(k):
        return sum(int(x[k])>0 for x in panel)
    def total(k):
        return sum(int(x[k]) for x in panel)
    summary=dict(assigned=len(panel),at2400=count('at2400'),at4800=count('at4800'),fork=count('active'),
                 copy_fork=sum(int(x['active'])>0 for x in old),copy_intact=sum(a.survival(old)),
                 mean_loop_fraction=a.mean(a.rate(panel,'connected','active')),
                 mean_at_cap=a.mean(a.rate(panel,'cap','active')),mean_depth3=a.mean(a.rate(panel,'deep','active')),
                 ticks=total('ticks')+sum(total(k+'_ticks') for k in r.OUTCOMES))
    for k in ('connected','hidden_delta','score_delta','action_delta','late_actions','gather_rest'):
        summary[k+'_origins']=count(k)
    for k in ('eligible','diagonal_copies','checks','replay_checks','sampled','eligible_lag7','no_loop',
              'hidden_delta','score_delta','action_delta','late','late_actions','gather_rest','positive','negative'):
        summary[k]=total(k)
    for k in r.OUTCOMES:
        summary[k]=count(k+'_active')
    tests=[a.exact(a.survival(panel),a.survival(old),'self_vs_copy',5)]
    tests.extend(a.exact(a.survival(panel),a.survival(panel,k),'self_vs_'+k,5) for k in r.OUTCOMES[1:])
    return [summary],tests


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=r.HERE/'data')
    p.add_argument('--comparison',type=Path,default=r.source.HERE/'data')
    p.add_argument('--record',action='store_true')
    args=p.parse_args()
    summary,tests=analyze(args.data,args.comparison)
    for name,rows in [('summary.csv',summary),('tests.csv',tests)]:
        check(args.record or (args.data/name).is_file(),'summary missing')
        a.table(args.data,name,rows)
        for x in rows:
            print(x)
    print('All assigned runs, historical controls, alternate checks and witnesses verified.')
