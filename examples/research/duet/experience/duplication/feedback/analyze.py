"""Rebuild paired sensory contrasts using every assigned founder."""
import argparse
from pathlib import Path
import sys
if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[6]))
from examples.research.duet.experience.duplication.feedback import run as r
from examples.research.duet.experience.duplication.relative import analyze as a

read,check=a.read,a.check


def validate(folder,comparison):
    old=a.validate(comparison)['copy']
    by_seed={int(x['seed']):x for x in old}
    controls=read(folder/'control-main.csv')
    check(controls==read(folder/'control-alt.csv') and [int(x['seed']) for x in controls]==r.CONTROL,
          'archive coverage')
    for row in controls:
        r.check_archive(row)
    anchors=read(folder/'energy.csv')
    expected=[r.ORIGINS[i] for i in (0,127,255)]+[k for k in r.ORIGINS if int(by_seed[k]['active'])][:2]
    check([int(x['seed']) for x in anchors]==list(dict.fromkeys(expected)),'energy subset')
    for row in anchors:
        check(row['arm']=='energy' and row['silence_sha256']==row['normal_sha256']==row['recent_sha256'],
              'silent channel changed result')
        check(all(row[k]==by_seed[int(row['seed'])][k] for k in r.RECHECK),'different energy control')
    panel=read(folder/'panel.csv')
    check(list(panel[0])==r.HEADER and [(int(x['seed']),r.ARMS.index(x['arm'])) for x in panel]==r.KEYS,
          'missing or repeated assignment')
    lookup={(int(x['seed']),r.ARMS.index(x['arm'])):x for x in panel}
    check(read(folder/'alternate.csv')==[lookup[k] for k in r.alternate_keys(panel)],'alternate drift')
    for row in panel:
        a.check_world(row,r.OUTCOMES)
        def x(k):
            return int(row[k])
        check(0<=x('sensed')<=x('active') and x('sensed')<=x('sensor_rows')<=x('width'),'sensor census')
        check(0<=x('copied')<=x('eligible') and x('checks')<=x('replay_checks')<=x('decisions'),'newborn checks')
        check(0<=x('last')<=x('replay_checks') and
              all(0<=x(k)<=x('last') for k in ('suppressed','replaced','old_energy')),'probe counts')
        check(x('sign_changes')%2==0 and 0<=x('sign_changes')<=x('nonempty')<=x('decisions'),'permutation')
        check(row['arm']=='shuffle' or not x('sign_changes'),'unexpected permutation')
        check(x('eligible_ticks')+x('singletons')<=x('ticks'),'timing')
        for k in ['entry',*r.OUTCOMES]:
            check(a.digest.fullmatch(row[k+'_inputs_sha256']),'missing auxiliary history')
        for k in r.OUTCOMES[1:]:
            if not x(k+'_altered'):
                check(row[k+'_inputs_sha256']==row['normal_inputs_sha256'],'unmodified history drift')
    return {'energy':old,**{arm:[x for x in panel if x['arm']==arm] for arm in r.ARMS[1:]}}


def analyze(folder,comparison):
    groups=validate(folder,comparison)
    summary=[]
    for arm,data in groups.items():
        def count(k):
            return sum(int(x[k])>0 for x in data)
        def total(k):
            return sum(int(x[k]) for x in data)
        aux=arm!='energy'
        summary.append(dict(arm=arm,assigned=len(data),at2400=count('at2400'),at4800=count('at4800'),
            fork=count('active'),intact=count('normal_active'),third=count('third_active'),
            silence=count('silence_active') if aux else '',recent=count('recent_active') if aux else '',
            mean_depth3=a.mean(a.rate(data,'deep','active')),mean_at_cap=a.mean(a.rate(data,'cap','active')),
            mean_sensed=a.mean(a.rate(data,'sensed','active')) if aux else '',
            sampled=total('last') if aux else '',mean_suppressed=a.mean(a.rate(data,'suppressed','last')) if aux else '',
            mean_replaced=a.mean(a.rate(data,'replaced','last')) if aux else '',
            mean_old_energy=a.mean(a.rate(data,'old_energy','last')) if aux else '',
            twins=total('checks'),rank_copies=total('copied') if aux else '',
            nonempty=total('nonempty') if aux else '',rotated_sign_changes=total('sign_changes') if aux else '',
            ticks=total('ticks')+sum(total(k+'_ticks') for k in (r.OUTCOMES if aux else r.OUTCOMES[:2]))))
    target=groups['intake']
    tests=[a.exact(a.survival(target),a.survival(groups[k]),'intake_vs_'+k,7)
           for k in ('energy','effort','amount','shuffle')]
    tests.extend(a.exact(a.survival(target),a.survival(target,k),'intake_vs_intake_'+k,7)
                 for k in ('third','silence','recent'))
    return summary,tests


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
    print('Every paired sensor trial, scoring intervention and alternate check verified.')
