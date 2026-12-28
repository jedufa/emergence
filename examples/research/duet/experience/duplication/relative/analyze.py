"""Recompute the signed paired outcomes and validate every published comparison."""
import argparse
import csv
from fractions import Fraction
from hashlib import sha256
import json
from math import comb
from pathlib import Path
import re
import sys
if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[6]))
from examples.research.duet.experience.duplication.relative import run as r

check=r.require
read=r.read
digest=re.compile(r'[0-9a-f]{64}')
N=len(r.ORIGINS)


def table(folder,name,rows):
    path=folder/name
    if path.exists():
        check(read(path)==[{k:str(v) for k,v in x.items()} for x in rows],f'{name} drift')
    else:
        with path.open('x',newline='') as out:
            w=csv.DictWriter(out,fieldnames=rows[0].keys(),lineterminator='\n')
            w.writeheader()
            w.writerows(rows)


def exact(left,right,label,tests,assigned=N):
    check(len(left)==len(right)==assigned,'missing pair')
    wins=sum(x>y for x,y in zip(left,right))
    losses=sum(x<y for x,y in zip(left,right))
    k=wins+losses
    # Compute the two tails exactly and cross-check by integer recurrence.
    p=min(1,Fraction(2*sum(comb(k,i) for i in range(min(wins,losses)+1)),2**k))
    term=1
    total=term
    for i in range(1,min(wins,losses)+1):
        term=term*(k+1-i)//i
        total+=term
    check(p==min(1,Fraction(2*total,1<<k)),'tail recurrence')
    adjusted=min(1,p*tests)
    return dict(comparison=label,wins=wins,losses=losses,ties=assigned-k,
                raw=format(float(p),'.12g'),adjusted=format(float(adjusted),'.12g'),
                favorable=int(wins>losses and adjusted<Fraction(1,20)))


def ratio(num,den):
    return Fraction(int(num),int(den)) if int(den) else Fraction(0)


def rate(data,num,den):
    return [ratio(row[num],row[den]) for row in data]


def mean(values):
    return format(float(sum(values)/len(values)),'.10g')


def survival(data,arm='normal'):
    return [int(int(row[arm+'_active'])>0) for row in data]


def check_world(row,branches):
    def x(key):
        return int(row[key])
    check(0<=x('at2400')<=512 and 0<=x('at4800')<=512 and 0<=x('active')<=512,'population')
    check(1<=x('ticks')<=57600 and x('ticks')<=x('decisions')<=512*x('ticks'),'development')
    check(not x('active') or x('ticks')==57600,'early fork')
    check(0<=x('deep')<=x('active') and 0<=x('cap')<=x('active'),'depth or cap')
    check(6*x('cap')<=x('width')<=6*x('active'),'width')
    check(0<=x('eligible')<=x('growths')<=2*x('births') and 0<=x('paid')<=x('decisions'),'events')
    check(all(digest.fullmatch(row[k]) for k in ('prefix_sha256','entry_sha256')),'source hash')
    for b in branches:
        a,t,d,n,p,u=[int(row[b+'_'+k]) for k in r.old.MEASURES]
        check(0<=a<=512 and 0<=t<=14400 and (not a or t==14400),'challenge')
        check(bool(t)==bool(x('active')) and t<=d<=512*t and 0<=n<=d and 0<=p<=d and 0<=u<=d,'continuation')
        h=row[b+'_sha256']
        check(digest.fullmatch(h) and (b!='normal' or u==0),'challenge hash')
        if not t:
            check(h==row['entry_sha256'],'empty fork changed')
        if b!='normal' and b!='withdraw' and not u:
            check(h==row['normal_sha256'],'unmodified choice drift')


def controls(root):
    a=read(root/'control-main.csv')
    b=read(root/'control-alt.csv')
    check(a==b and [(int(x['seed']),r.ARMS.index(x['arm'])) for x in a]==r.CONTROL_KEYS,
          'control agreement')
    for row in a:
        r.compare_control(row)


def validate(root):
    controls(root)
    rows=read(root/'panel.csv')
    check(list(rows[0])==r.HEADER and [(int(x['seed']),r.ARMS.index(x['arm'])) for x in rows]==r.KEYS,
          'panel inventory')
    by_key={(int(x['seed']),r.ARMS.index(x['arm'])):x for x in rows}
    check(read(root/'alternate.csv')==[by_key[k] for k in r.alternate_keys(rows)],'alternate coverage')
    for row in rows:
        a=row['arm']
        def x(k):
            return int(row[k])
        check_world(row, r.NAMES if a=='transfer' else r.NAMES[:2])
        check(0<=x('favors')+x('avoids')<=x('changes')<=x('probes')<=x('all_probes'),'probes')
        check(x('changes')<=x('all_changes')<=x('all_probes'),'total changes')
        check(bool(x('first_block'))==bool(x('all_changes')) and 0<=x('first_block')<=24,'latency')
        check(0<=x('ref_agents')<=x('active') and x('ref_agents')<=x('refs')<=10*x('ref_agents'),'references')
        check(x('appended')==(x('eligible') if a in ('template','transfer') else 0),'eligibility')
        check(0<=x('action_delta')<=x('score_delta')<=x('samples')<=x('decisions'),'transfer probes')
        check(bool(x('first_delta'))==bool(x('action_delta')) and 0<=x('first_delta')<=x('ticks'),'delta')
        if a!='transfer':
            check(not x('samples') and not x('moved') and not row['withdraw_sha256'],'unassigned transfer')
        if a in ('template','transfer'):
            check(not x('marks') and not x('placed'),'mixed interpretation')
        for b in ['entry','normal','third']+(['withdraw'] if a=='transfer' else []):
            check(digest.fullmatch(row[b+'_refs_sha256']),'missing reference hash')
    return {arm:[row for row in rows if row['arm']==arm] for arm in r.ARMS}


def analyze(root):
    groups=validate(root)
    summary=[]
    for arm,data in groups.items():
        def count(k):
            return sum(int(x[k])>0 for x in data)
        def total(k):
            return sum(int(x[k]) for x in data)
        summary.append(dict(arm=arm,assigned=N,at2400=count('at2400'),at4800=count('at4800'),
            fork=count('active'),late_probed=count('probes'),late_responsive=count('changes'),
            ever_responsive=count('all_changes'),mean_response=mean(rate(data,'changes','probes')),
            mean_favors=mean(rate(data,'favors','probes')),mean_avoids=mean(rate(data,'avoids','probes')),
            mean_depth3=mean(rate(data,'deep','active')),mean_at_cap=mean(rate(data,'cap','active')),
            newborn_copies=total('eligible'),inherited_refs=total('passed'),conflicts=total('conflicts'),
            nested=total('nested'),shared=total('shared'),moved=total('moved'),clamped=total('limited'),
            append_checks=total('neutral_checks')+total('checks'),changed_founders=count('action_delta'),
            decisions_sampled=total('samples'),different_scores=total('score_delta'),
            different_choices=total('action_delta'),intact=count('normal_active'),replace=count('third_active'),
            withdraw=count('withdraw_active') if arm=='transfer' else '',
            ticks=total('ticks')+total('normal_ticks')+total('third_ticks')+
                (total('withdraw_ticks') if arm=='transfer' else 0)))
    tests=[]
    for b in ('template','copy','random'):
        for outcome,func in (('response',lambda d:rate(d,'changes','probes')),('survival',survival)):
            tests.append(exact(func(groups['transfer']),func(groups[b]),f'transfer_vs_{b}_{outcome}',6))
    return summary,tests


def report(root,record):
    summary,tests=analyze(root)
    for name,rows in [('summary.csv',summary),('tests.csv',tests)]:
        check(record or (root/name).is_file(),'summary missing')
        table(root,name,rows)
        for x in rows:
            print(x)
    print('All assigned founders, historical hashes, alternate builds and paired comparisons verified.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=r.HERE/'data')
    p.add_argument('--record',action='store_true')
    a=p.parse_args()
    report(a.data,a.record)
