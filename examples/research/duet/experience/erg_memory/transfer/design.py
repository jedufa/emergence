"""One fixed prefix, ten structural conditions and three reading controls."""
from itertools import combinations
from pathlib import Path
import json
import sys
if __package__:
    from ..lineage import timing as t
else:
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
    from erg_memory.lineage import timing as t

HERE=Path(__file__).resolve().parent
v,check=t.a.v,t.check
CUT=5120
STRUCTURE=('B','XB','C','XC','WC','RC','F','XF','WF','RF')
PANELS=('B XB C XC WC RC F XF WF RF','XB C XC WC RC F XF WF RF',
        'C XC WC RC F XF WF RF','XC WC RC F XF WF RF','WC RC F XF WF RF',
        'RC F XF WF RF','F XF WF','XF WF RF','WF RF','RF F',
        'LB B','LC C','LF F')
ORDER=tuple('half_'+p.split()[0].lower() for p in PANELS)


def design():
    names={0:'blank',1:'copy',2:'fresh'}
    def arm(code):
        m,l,i=t.RULES[code]
        label=t.a.label((m,l,i))
        check(label.startswith(names[m]),'growth name')
        return dict(arm_id=label,mode=m,law=l,intervention=i)
    source=v.read(HERE/'plans/withdrawal.json')
    panels={}
    edges=[]
    terms={}
    for name,row in zip(ORDER,PANELS,strict=True):
        codes=row.split()
        arms=[arm(k) for k in codes]
        cap=600+240*len(codes)
        spec=dict(source,founders=CUT,arms=arms,control_arm=arms[0]['arm_id'],
            question="Does transmission add distinct survival outcomes beyond the initial 2048 origins, and does withdrawal preserve more copy wins?",
            hypothesis="Some exchange successes occur where all ordinary growth rules fail, and the original reading usually buys challenge time.",
            alternative="Only the early block shows new winners under exchange, or the duration sign reverses later.",
            prediction="In both 3072-origin blocks predict an exchange-only and an ordinary-only success, greater retention under copy across both withdrawals, and longer intact duration.",
            falsifier="A zero upper bound on required wins, a nonpositive upper bound on the rate gap or any nonpositive duration contrast rejects the respective prediction. A straddling interval stays open.",
            budget=dict(source['budget'],max_gpu_seconds=cap,max_elapsed_seconds=cap+300))
        conditions=v.check_plan(spec)
        terms[name]=tuple(conditions.values()),0
        edges.extend(frozenset((codes[0],x)) for x in codes[1:])
        panels[name]=spec
    expected={frozenset(pair) for pair in combinations(STRUCTURE,2)}
    expected.update(frozenset((x,'L'+x)) for x in 'BCF')
    check(len(edges)==len(expected)==48 and set(edges)==expected,'pair coverage')
    check(t.q.reduce_system(terms)[1]==13,'rank')
    return panels


def verify():
    panels=design()
    for name,p in panels.items():
        check(p==v.read(HERE/'plans'/(name+'.json')),'changed design')
    return sum(len(x['arms'])*x['founders'] for x in panels.values())


if __name__=='__main__':
    print('Assigned rows',verify())
