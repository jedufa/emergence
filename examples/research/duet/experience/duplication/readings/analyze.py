"""Audit genuine and duplicate readings and isolate opposing signs."""
import argparse
from pathlib import Path
import sys
if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[6]))
from examples.research.duet.experience.duplication.readings import run as r
from examples.research.duet.experience.duplication.outcomes import analyze as other
from examples.research.duet.experience.duplication.relative import analyze as a

read,check=r.read,r.check


def validate(folder,comparison,discovery):
    check((folder/'identity.txt').read_text()==r.fingerprint()+'\n','changed driver')
    groups=other.validate(comparison,discovery)
    controls=read(folder/'control-main.csv')
    check(controls==read(folder/'control-alt.csv') and
          [int(x['seed']) for x in controls[:2]]==r.s.CONTROL,'archive coverage')
    for row in controls[:2]:
        r.s.check_archive(row)
    check(controls[2:]==r.anchors(comparison),'different energy control')
    panel=read(folder/'panel.csv')
    check(list(panel[0])==list(r.names(dict.fromkeys(r.s.HEADER))) and
          [(int(x['seed']),r.ARMS.index(x['arm'])) for x in panel]==r.KEYS,'assignment inventory')
    lookup={(int(x['seed']),r.ARMS.index(x['arm'])):x for x in panel}
    check(read(folder/'alternate.csv')==[lookup[k] for k in r.alternate_keys(panel)],'alternate drift')
    for row in panel:
        a.check_world(row,r.BRANCHES)
        def x(k):
            return int(row[k])
        check(0<=x('sensed')<=x('active') and x('sensed')<=x('sensor_rows')<=x('width'),'sensor census')
        check(0<=x('copied')<=x('eligible') and x('checks')<=x('replay_checks')<=x('decisions'),'replays')
        check(0<=x('last')<=x('replay_checks') and
              all(0<=x(k)<=x('last') for k in ('repeat_all','repeat_opposed','old_energy')),'probes')
        check(0<=x('opposed_rows')<=x('sensor_rows') and 0<=x('nonempty')<=x('decisions'),'counts')
        if row['arm']=='duplicate':
            check(not x('repeat_all') and not x('repeat_opposed'),'duplicate probe')
            for k in r.BRANCHES[1:]:
                check(not x(k+'_altered'),'identical input changed scores')
                for m in r.s.source.old.MEASURES:
                    check(row[k+'_'+m]==row['normal_'+m],'identical input changed trajectory')
        for k in ['entry',*r.BRANCHES]:
            check(a.digest.fullmatch(row[k+'_inputs_sha256']),'missing auxiliary history')
        for k in r.BRANCHES[1:]:
            if not x(k+'_altered'):
                check(row[k+'_inputs_sha256']==row['normal_inputs_sha256'],'unmodified history drift')
    groups.update({arm:[x for x in panel if x['arm']==arm] for arm in r.ARMS[1:]})
    return groups


def analyze(folder,comparison,discovery):
    groups=validate(folder,comparison,discovery)
    summary=[]
    for arm in r.ARMS[1:]:
        data=groups[arm]
        def count(k):
            return sum(int(x[k])>0 for x in data)
        def total(k):
            return sum(int(x[k]) for x in data)
        summary.append(dict(arm=arm,assigned=len(data),at2400=count('at2400'),at4800=count('at4800'),
            fork=count('active'),intact=count('normal_active'),repeat_other=count('other_active'),
            repeat_all=count('all_active'),repeat_opposed=count('opposed_active'),
            occupants=total('active'),sensed=total('sensed'),rows=total('width'),
            opposed_rows=total('opposed_rows'),sampled=total('last'),changed_all=total('repeat_all'),
            changed_opposed=total('repeat_opposed'),at_cap=total('cap'),
            ticks=total('ticks')+sum(total(k+'_ticks') for k in r.BRANCHES)))
    fixed=a.survival(groups['pair'])
    tests=[a.exact(fixed,a.survival(groups[k]),'pair_vs_'+k,6,assigned=len(r.ORIGINS))
           for k in ('duplicate','energy','balance')]
    tests.extend(a.exact(fixed,a.survival(groups['pair'],k),'pair_vs_repeat_'+k,6,assigned=len(r.ORIGINS))
                 for k in ('all','opposed','other'))
    return summary,tests


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=r.HERE/'data')
    p.add_argument('--comparison',type=Path,default=r.source.HERE/'data')
    p.add_argument('--discovery',type=Path,default=r.s.HERE/'data')
    p.add_argument('--record',action='store_true')
    args=p.parse_args()
    summary,tests=analyze(args.data,args.comparison,args.discovery)
    for name,rows in [('summary.csv',summary),('tests.csv',tests)]:
        check(args.record or (args.data/name).is_file(),'summary missing')
        a.table(args.data,name,rows)
        for x in rows:
            print(x)
    print('Raw-reading controls, selected alternate builds and all paired tests verified.')
