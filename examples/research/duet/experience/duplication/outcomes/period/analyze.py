"""Recompute all lag contrasts using one vote per assigned key."""
from pathlib import Path
import argparse
import sys
if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[7]))
from examples.research.duet.experience.duplication.outcomes.period import study as t
a,check,read=t.a,t.check,t.read


def audit(folder,comparison,discovery,record):
    check((folder/'identity.txt').read_text()==t.identity(),'study identity')
    rows=read(folder/'main.csv')
    check(list(rows[0])==list(t.renamed(dict.fromkeys(t.s.HEADER))),'column order')
    check([int(x['seed']) for x in rows]==t.KEYS and len(rows)==96,'assignment')
    check(read(folder/'alt.csv')==[x for x in rows if int(x['seed']) in t.alternate(rows)],'alternate drift')
    control=t.r.anchor(discovery)
    for mode in ('main','alt'):
        check(read(folder/('control-'+mode+'.csv'))==[control],'two-phase control')
    matched=[x for x in read(comparison/'panel.csv') if x['arm']=='intake' and int(x['seed']) in t.KEYS]
    check([int(x['seed']) for x in matched]==t.KEYS,'paired keys')
    for row in rows:
        a.check_world(row,t.BRANCHES)
        def x(k):
            return int(row[k])
        check(row['arm']=='three' and not x('sign_changes'),'arm')
        check(0<=x('sensed')<=x('active') and x('sensed')<=x('sensor_rows')<=x('width'),'census')
        check(0<=x('copied')<=x('eligible') and x('checks')<=x('replay_checks')<=x('decisions'),'copies')
        check(0<=x('last')<=x('replay_checks') and
              all(0<=x(k)<=x('last') for k in ('suppressed','replaced','old_energy')),'probes')
        for k in ('entry',*t.BRANCHES):
            check(a.digest.fullmatch(row[k+'_inputs_sha256']),'missing auxiliary history')
        for k in t.BRANCHES[1:]:
            if not x(k+'_altered'):
                check(row[k+'_inputs_sha256']==row['normal_inputs_sha256'],'unmodified history drift')
    pairs=[('normal','lag2'),('normal','lag3'),('normal','lag4'),('lag2','lag3'),('lag4','lag3')]
    tests=[a.exact(a.survival(rows,x),a.survival(rows,y),x+'_vs_'+y,5,assigned=len(rows)) for x,y in pairs]
    counts=[]
    for phases,group,names in ((2,matched,('normal','recent')),(3,rows,('normal','lag2','lag3','lag4'))):
        def n(k):
            return sum(int(x[k])>0 for x in group)
        for k in names:
            counts.append(dict(phases=phases,scoring='lag2' if k=='recent' else k,assigned=len(group),
                at2400=n('at2400'),at4800=n('at4800'),fork=n('active'),intact_or_intervened=n(k+'_active'),
                changed_scores=sum(int(x[k+'_altered']) for x in group),
                challenge_ticks=sum(int(x[k+'_ticks']) for x in group)))
    for name,data in [('summary.csv',counts),('tests.csv',tests)]:
        check(record or (folder/name).is_file(),'summary missing')
        a.table(folder,name,data)
    common=sum(x*y for x,y in zip(a.survival(matched),a.survival(rows),strict=True))
    print('Matched survivors in both environments',common)
    print('Additional ticks',sum(int(x['ticks']) for x in rows)+sum(x['challenge_ticks'] for x in counts[2:]))
    print('All assignments and checks verified.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=t.HERE/'data')
    p.add_argument('--comparison',type=Path,default=t.r.HERE/'data')
    p.add_argument('--discovery',type=Path,default=t.s.HERE/'data')
    p.add_argument('--record',action='store_true')
    args=p.parse_args()
    audit(args.data,args.comparison,args.discovery,args.record)
