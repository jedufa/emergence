"""Verify every fresh assignment and all prespecified paired comparisons."""
import argparse
from pathlib import Path
import sys
if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[6]))
from examples.research.duet.experience.duplication.outcomes import run as r
from examples.research.duet.experience.duplication.relative import analyze as a
from examples.research.duet.experience.duplication.feedback import run as s

read,check=r.read,r.check


def validate(folder,discovery):
    check((folder/'identity.txt').read_text()==r.fingerprint()+'\n','changed driver')
    controls=read(folder/'control-main.csv')
    check(controls==read(folder/'control-alt.csv') and
          [int(x['seed']) for x in controls]==[*s.CONTROL,r.ANCHOR],'archive coverage')
    for row in controls[:2]:
        s.check_archive(row)
    check(controls[2]==r.anchor(discovery),'signed intake control')
    panel=read(folder/'panel.csv')
    check(list(panel[0])==s.HEADER and [(int(x['seed']),r.ARMS.index(x['arm'])) for x in panel]==r.KEYS,
          'missing or repeated assignment')
    lookup={(int(x['seed']),r.ARMS.index(x['arm'])):x for x in panel}
    check(read(folder/'alternate.csv')==[lookup[k] for k in r.alternate_keys(panel)],'alternate drift')
    for row in panel:
        a.check_world(row,s.OUTCOMES)
        def x(k):
            return int(row[k])
        check(0<=x('sensed')<=x('active') and x('sensed')<=x('sensor_rows')<=x('width'),'sensor census')
        check(0<=x('copied')<=x('eligible') and x('replay_checks')<=x('decisions'),'copy checks')
        check(0<=x('last')<=x('replay_checks') and
              all(0<=x(k)<=x('last') for k in ('suppressed','replaced','old_energy')),'probe counts')
        check(x('sign_changes')==0 and 0<=x('nonempty')<=x('decisions'),'event count')
        check(x('eligible_ticks')+x('singletons')<=x('ticks'),'timing')
        if row['arm']=='energy':
            check(all(not x(k) for k in ('sensed','copied','replay_checks','silence_altered','recent_altered')),
                  'unexpected energy-only sensor')
        else:
            check(x('checks')<=x('replay_checks'),'missing newborn check')
        for k in ['entry',*s.OUTCOMES]:
            check(a.digest.fullmatch(row[k+'_inputs_sha256']),'missing auxiliary history')
        for k in s.OUTCOMES[1:]:
            if not x(k+'_altered'):
                check(row[k+'_inputs_sha256']==row['normal_inputs_sha256'],'unmodified history drift')
    return {arm:[x for x in panel if x['arm']==arm] for arm in r.ARMS}


def analyze(folder,discovery):
    groups=validate(folder,discovery)
    summary=[]
    for arm,data in groups.items():
        def count(k):
            return sum(int(x[k])>0 for x in data)
        def total(k):
            return sum(int(x[k]) for x in data)
        aux=arm!='energy'
        summary.append(dict(arm=arm,assigned=len(data),at2400=count('at2400'),at4800=count('at4800'),
            fork=count('active'),intact=count('normal_active'),third=count('third_active'),
            silence=count('silence_active'),recent=count('recent_active'),
            mean_depth3=a.mean(a.rate(data,'deep','active')),mean_at_cap=a.mean(a.rate(data,'cap','active')),
            mean_sensed=a.mean(a.rate(data,'sensed','active')),sampled=total('last'),
            mean_suppressed=a.mean(a.rate(data,'suppressed','last')) if aux else '',
            mean_replaced=a.mean(a.rate(data,'replaced','last')) if aux else '',
            ticks=total('ticks')+sum(total(k+'_ticks') for k in s.OUTCOMES)))
    contrasts=[(k,'energy') for k in r.ARMS[1:]]+[
        ('intake','polarity'),('intake','balance'),('polarity','direction'),('balance','direction')]
    tests=[a.exact(a.survival(groups[x]),a.survival(groups[y]),x+'_vs_'+y,len(contrasts),
                   assigned=len(r.ORIGINS)) for x,y in contrasts]
    return summary,tests


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=r.HERE/'data')
    p.add_argument('--discovery',type=Path,default=s.HERE/'data')
    p.add_argument('--record',action='store_true')
    args=p.parse_args()
    summary,tests=analyze(args.data,args.discovery)
    for name,rows in [('summary.csv',summary),('tests.csv',tests)]:
        check(args.record or (args.data/name).is_file(),'summary missing')
        a.table(args.data,name,rows)
        for x in rows:
            print(x)
    print('All fresh outcome histories, controls, selected alternate builds and exact tests verified.')
