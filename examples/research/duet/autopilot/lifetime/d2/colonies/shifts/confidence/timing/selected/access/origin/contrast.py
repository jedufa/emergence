"""Cross natural and designed mutations under identical isolated lives."""
import argparse
import csv
from . import generate as g
from .. import census as c


def equivalent(left,right):
    """Compare possible decisions, starting from private row zero."""
    pending=[(0,0)]
    visited=set()
    while pending:
        a,b=pending.pop()
        if (a,b) in visited:
            continue
        visited.add((a,b))
        if left[a]!=right[b]:
            return False
        for cue in range(3):
            grab=(int(left[a])>>cue)&1
            for gain in range(1+int(cue!=1 and grab)):
                key=8+2*cue+gain
                pending.append((int(left[key+6*a]),int(right[key+6*b])))
    return True


def scores():
    with (g.HERE.parent/'natural/transitions.csv').open() as f:
        births={int(x['birth']):x for x in csv.DictReader(f)}
    target=g.base.CODE
    tables={}
    for b in g.BIRTHS:
        tables['parent_'+str(b)]=births[b]['parent_code']
        tables['child_'+str(b)]=births[b]['child_code']
    for i in (0,1):
        for j in (0,1):
            # Two independent edits relative to the selected final draw.
            raw=list(target)
            if i:
                raw[30]='5'
            if j:
                raw[36]='0'
            tables[f'bit90_{i}_bit109_{j}']=''.join(raw)
    for b in g.BIRTHS:
        g.check(equivalent(tables['parent_'+str(b)],tables['bit90_1_bit109_1']),'parent policy')
        g.check(equivalent(tables['child_'+str(b)],tables['bit90_1_bit109_0']),'child policy')
        g.check(not equivalent(tables['child_'+str(b)],tables['parent_'+str(b)]),'changed policy')
    output={}
    for key,score in zip(tables,c.solve([(t,192,64) for t in tables.values()]),strict=True):
        output[key]={arm:dict(zip(c.FIELDS,map(lambda x:round(x,9),values),strict=True))
                     for arm,values in score.items()}
    for b in g.BIRTHS:
        g.check(output['child_'+str(b)]==output['bit90_1_bit109_0'],'child scores')
    return output


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('--write',action='store_true')
    x=scores()
    g.base.g.family.r.save(g.HERE/'isolated.json',x,a.parse_args().write)
    for k,v in x.items():
        print(k,list(v['after'].values())[:2])
