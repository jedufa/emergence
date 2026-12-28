"""Constructive feasibility of extreme entry overlaps with the same survival counts."""
import json
if __package__:
    from . import verify as v
else:
    import verify as v

t,check=v.t,v.check


def feasibility(n,required,entries):
    check(0<=required<=n and len(entries)==3 and all(0<=y<=n for y in entries),
          'invalid totals')
    return dict(all_enter_slack=min(entries)-required,
                only_required_slack=n-required-max(entries))


def summarize(c):
    # Every survivor was either an ordinary success or an intervention rescue.
    # Allow overlaps even across growth rules. No equality is assumed.
    arms=t.RULES
    check(set(c.alive)==set(arms.values()),'missing arm')
    baseline=sum(c.alive[arms[u]] for u in 'BCF')
    extra=0
    for name,y in arms.items():
        control=arms[name[-1]]
        if control==y:
            continue
        p=c.pair(control,y)
        check(p is not None,'missing intervention comparison')
        extra+=p['gains']
        if name.startswith('L'):
            check(p['gains']==0 and (name=='LB' or c.alive[y]==0),'new substitution winner')
    ceiling=baseline+extra
    entries=[c.entry[k] for k in range(3)]
    result=feasibility(c.size,ceiling,entries)
    check(min(result.values())>=0,'insufficient slack for construction')
    return dict(size=c.size,entries=entries,ordinary_sum=baseline,possible_additions=extra,
                upper_union=ceiling,**result)


def evaluate(data):
    t.a.analyze(data)
    blocks={}
    previous=None
    for n in (38,792,2048,8192):
        c=t.a.Cohort(n)
        for p,r in data.values():
            if p['founders']==n and r['state']=='completed':
                c.add(p,r)
        block=c.net(previous) if previous else c
        blocks[str(block.size)]=summarize(block)
        previous=c
    blocks['full']=summarize(previous)
    check(sum(v['size'] for k,v in blocks.items() if k!='full')==8192,'cut sizes')
    return blocks


if __name__=='__main__':
    print(json.dumps(evaluate(v.v.verify()),indent=2,sort_keys=True))
