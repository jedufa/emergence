"""Check the two surviving writer lineages and independently decode row 2."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from inspect_fork import parse, express, evaluate, coefficients

def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))

def check(folder):
    marks=read(folder/'frame.marks.csv')
    chain={int(x['node']):x for x in read(folder/'frame.ancestry.csv')}
    actions=sorted(read(folder/'frame.actions.csv'),key=lambda a:int(a['slot']))
    reached=set()
    roots=Counter()
    for m in marks:
        node=int(m['leaf'])
        hops=0
        child=chain[node]
        assert (child['agent'],child['side'],child['site'],child['value'])==(
            m['agent'],m['side'],m['site'],m['value'])
        assert child['hops']==m['hops']
        root=int(child['root'])
        while node:
            reached.add(node)
            x=chain[node]
            assert x['site']==m['site'] and x['value']==m['value'] and int(x['root'])==root
            parent=int(x['parent'])
            if parent:
                p=chain[parent]
                assert parent<node and int(p['tick'])<int(x['tick'])
                assert int(p['hops'])+1==int(x['hops'])
                assert p['source_row']==x['source_row']
                hops+=1
            else:
                assert node==root and int(x['hops'])==0
                assert (x['agent'],x['tick'],x['side'],x['source_row'])==(
                    m['writer'],m['write_tick'],m['write_side'],m['source_row'])
            node=parent
        assert hops==int(m['hops'])
        roots[(m['writer'],m['write_tick'],m['write_side'],m['site'],m['source_row'],m['value'])]+=1
    assert reached==set(chain)
    assert len(marks)==365 and len({m['agent'] for m in marks})==246
    assert len(roots)==2
    by_agent={}
    for m in marks:
        by_agent.setdefault(m['agent'],[]).append(m)
    formulas=Counter()
    changes=Counter()
    clip=0
    for a,sides,hist_hidden,hist in parse(folder/'frame.entry',actions):
        m=[m for m in by_agent.get(a['agent'],[]) if m['site']=='31']
        if not m:
            continue
        actual=express(*sides)
        hidden,scores=evaluate(actual,hist)
        assert tuple(hidden)==hist_hidden
        polynomial=coefficients(actual)[2][:3]
        exact=sum(x*y for x,y in zip(polynomial,hist))
        clip+=exact!=hidden[2]
        for x in m:
            s=sides[int(x['side'])][1]
            assert s[31]==-1
            s[31]=0
        alt=express(*sides)
        post=coefficients(alt)[2][:3]
        after,new_scores=evaluate(alt,hist)
        assert bool(int(a['score_delta_links'])) or scores==new_scores
        k=(tuple(polynomial),tuple(post))
        formulas[k]+=1
        if a['actual']!=a['remove_links']:
            changes[k]+=1
    p={
        'roots':[{'writer':k[0],'tick':k[1],'strand':k[2],'site':k[3],
                  'source_row':k[4],'sign':k[5],'surviving_marks':v} for k,v in sorted(roots.items())],
        'ancestry_nodes':len(chain),
        'hops_range':[min(int(m['hops']) for m in marks),max(int(m['hops']) for m in marks)],
        'row2_linear_polynomial_before_after_removing_the_link':[
            {'before':k[0],'after':k[1],'carriers':v,'changed_action':changes[k]}
            for k,v in formulas.most_common()],
        'linear_mismatch_in_observed_histories':clip,
        'action_changes':{k:sum(a[k]!=a['actual'] for a in actions)
                          for k in ('remove_third','remove_complement','remove_sensor','remove_links','remove_all','replace_lag3')},
        'gather_rest_changes_on_link_removal':sum(a['actual']=='5' and a['remove_links']=='0' for a in actions),
        'link_removal_and_lag3_replacement_overlap':sum(
            a['actual']!=a['remove_links'] and a['actual']!=a['replace_lag3'] for a in actions),
    }
    return p

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    res=check(a.folder)
    body=json.dumps(res,indent=2,sort_keys=True)+'\n'
    print(body,end='')
    if a.out:
        with a.out.open('x') as f:f.write(body)
