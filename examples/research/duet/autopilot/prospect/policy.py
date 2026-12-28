"""Pure allocation rules. No result file access or simulation imports."""
from __future__ import annotations
from fractions import Fraction
from hashlib import sha256
from collections import Counter

def share(x): return Fraction(x['carriers'],x['living'])
def boundary(x): return abs(share(x)-Fraction(1,3))
def response(x): return Fraction(x['response_n'],x['response_d'] or 1)
def error(x): return x['forecast']!=bool(x['end'])
def priority(x): return (not (error(x) or x['behavioral']!=bool(x['end'])),
                          not bool(x['end'] or x['restricted']),boundary(x),x['seed'])
def blind(x): return sha256(f"duet-audit-1/{x['seed']}".encode()).hexdigest()

def select(rows,n=16):
    choices={}
    living=[x for x in rows if x['living']]
    if len(living)<n or n<6: raise ValueError('inadequate population')
    for count,rule,reason in [(n-4,priority,'original'),(2,lambda x:(-response(x),x['seed']),'response'),
                              (2,blind,'audit')]:
        leftover=sorted((x for x in living if x['seed'] not in choices),key=rule)
        for x in leftover[:count]: choices[x['seed']]=dict(x,selection=reason)
    if len(choices)!=n: raise ValueError('duplicate origin')
    return choices

def find(x,answers):
    original=bool(x['end'])
    wins=sum(bool(p['intact']) for p in answers)
    flips=sum(bool(p['intact'])!=original for p in answers)
    losses=sum(bool(p['intact']) and not p['restricted'] for p in answers)
    reversals=sum(bool(p['restricted']) and not p['intact'] for p in answers)
    return dict(observed=len(answers),wins=wins,losses=losses,flips=flips,
                replicated_error=error(x) and len(answers)-flips>=2,
                field_sensitive=flips>0,repeated_loss=losses>=2,benefit=reversals>0)

EVENTS=['replicated_error','field_sensitive','repeated_loss','benefit']
def score(cohort,history):
    d={k:find(x,history.get(k,[])) for k,x in cohort.items()}
    cost=Counter()
    for seq in history.values():
        for p in seq:
            cost.update({'pairs':1,'ticks':p['ticks'],'decisions':p['decisions']})
    return dict(**cost,**{name:sum(v[name] for v in d.values()) for name in EVENTS})

def rank(x,history):
    seq=history.get(x['seed'],[])
    v=find(x,seq)
    open_error=error(x) and not v['replicated_error']
    return (not (open_error or v['losses']==1 or v['benefit']),not v['field_sensitive'],
            not bool(x['end']),boundary(x),len(seq),x['seed'])

def choose(cohort,fields,history,wave):
    if wave not in [0,1,2]: raise ValueError('unknown wave')
    size=len(cohort)//2
    xs=list(cohort.values())
    if wave==0: selected=xs
    else:
        selected=sorted(xs,key=lambda x:rank(x,history))[:size-(2 if wave==2 else 0)]
        if wave==2:
            rest=[x for x in xs if x not in selected]
            selected+=sorted(rest,key=lambda x:(len(history.get(x['seed'],[])),blind(x)))[:2]
    return [(x['seed'],fields[len(history.get(x['seed'],[]))]) for x in selected]

def compare(cohort,fields,full,choose_wave=choose):
    history={}
    for i in range(3):
        for s,f in choose_wave(cohort,fields,history,i):
            history.setdefault(s,[]).append(full[s,f])
    fixed={s:[full[s,f] for f in fields[:2]] for s in cohort}
    richest=sorted(cohort,key=lambda s:(-share(cohort[s]),s))[:len(cohort)//2]
    high={s:[full[s,f] for f in fields[:4]] for s in richest}
    truth={s:[full[s,f] for f in fields] for s in cohort}
    return {k:score(cohort,h) for k,h in [('adaptive',history),('fixed',fixed),('high_share',high),('full',truth)]}
