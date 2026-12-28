"""Recover thirteen arm totals without assuming the result of the exception job."""
from itertools import combinations
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
if __package__:
    from ..exchange import sums as q
else:
    sys.path.insert(0,str(HERE.parents[1]))
    from erg_memory.exchange import sums as q

check, s, a = q.check, q.s, q.a
RULES = dict(B=q.B,C=q.C,F=q.F,XB=q.XB,XC=q.XC,XF=q.XF,WC=q.WC,RC=q.RC,
             WF=q.WF,RF=q.RF,LB=q.LB,LC=q.LC,LF=q.LF)
PLANS = dict(wf_links='WF B C XB XC XF',rf_links='RF B C XB XC XF',
             wc_links='WC B F XB XC XF RC WF RF',rc_links='RC B F XB XC XF WF RF')
DESIGNS = {**q.STUDY,**{k:tuple(RULES[t] for t in arms.split()) for k,arms in PLANS.items()}}
PRIMARY = set(q.STUDY)-{'exception'} | {'wf_links','rf_links'}


def solve(t):
    """Use only the original ten totals and the three fresh comparisons."""
    check(PRIMARY<=set(t), 'unobserved totals')
    c = q.duration.solve({k:t[k] for k in q.duration.DESIGNS if k in t})
    d = dict(C=c['copy'],LC=c['lag3'],WC=c['withdraw'],RC=c['row3'],XC=c['exchange'])
    d['XF'] = t['cross_fresh']-d['C']
    j = t['cross_blank']-d['XF']-d['C']
    d['B'] = t['cross_copy']-d['XC']-d['XF']-j
    k = d['B']+d['C']+d['XC']+d['XF']
    twice = t['wf_links']+t['rf_links']-2*k-t['fresh_marks']
    check(twice%2==0,'noninteger blank exchange')
    d['XB'] = twice//2
    d['F'] = j-d['XB']
    d['LB'] = t['blank8192']-d['B']-d['C']-d['XF']-d['XB']
    d['WF'] = t['wf_links']-k-d['XB']
    d['RF'] = t['rf_links']-k-d['XB']
    d['LF'] = t['fresh8192']-d['B']-d['C']-d['XF']-d['F']-t['fresh_marks']
    check(set(d)==set(RULES) and all(type(x) is int and x>=0 for x in d.values()),'negative or missing arm')
    by_arm = {RULES[k]:v for k,v in d.items()}
    for key in set(t)&set(DESIGNS):
        check(sum(by_arm[a] for a in DESIGNS[key])==t[key],'contradictory total '+key)
    return d


def recover(panels):
    c = s.load(panels)
    terms = {}
    for stem,(p,r) in panels.items():
        if p['founders']!=8192 or r['state']!='completed':
            continue
        arms = tuple(a.v.check_plan(p).values())
        if stem in DESIGNS:
            check(set(arms)==set(DESIGNS[stem]),'wrong arms')
        terms[stem] = arms,r['performance']['logical_world_ticks']
    d = solve({name:t for name,(_,t) in terms.items()})
    by_arm = {RULES[k]:v for k,v in d.items()}
    check(q.reduce_system(terms)==(by_arm,13),'elimination and subtractions disagree')
    developments = q.development(c,terms,by_arm)
    contrasts = {}
    for rule in 'BCF':
        labels = [tag+rule for tag in ('','X','W','R','L') if tag+rule in RULES]
        for left,right in combinations(labels,2):
            u,v = RULES[left],RULES[right]
            check(u[0]==v[0],'different developmental paths')
            pair = c.pair(u,v)
            flips = (pair['losses'],pair['gains']) if pair else None
            contrasts[left+'-'+right] = q.duration.contrast(
                d[left]-d[right],c.entry[u[0]],c.alive[u],c.alive[v],flips,c.size)
    required = ('B-LB','XB-LB','F-LF','XF-LF')
    return dict(arms=d,development=developments,within_growth=contrasts,
                all_four_positive=all(contrasts[k]['joint_failure_ticks_bounds'][0]>0 for k in required))


def interruption(panels):
    p,final=panels['fresh_marks']
    prior=a.v.read(HERE/'interrupt.json')
    check(a.v.check(p,prior)=={} and prior['state']=='held' and
          prior['terminal_reason']=='gpu_active_process', 'interruption')
    check(final['audit_state']=='verified_complete' and
          a.v.timestamp(prior['updated_at'])<a.v.timestamp(final['updated_at']), 'completion')
    for key in ('source_revision','native_plan_sha256','plan_sha256','engine_sha256'):
        check(prior[key]==final[key],'changed plan on recovery')
    for section,fields in (('rows',('committed_rows','committed_batches')),
                           ('performance',('logical_world_ticks','physical_world_ticks'))):
        for key in fields:
            check(final[section][key]>=prior[section][key],'lost work')


if __name__=='__main__':
    data = a.v.verify()
    interruption(data)
    print(json.dumps(recover(data),indent=2,sort_keys=True))
