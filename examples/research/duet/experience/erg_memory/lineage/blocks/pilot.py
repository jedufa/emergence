"""Use the exact pilot histogram as an extra constraint on ten-way survival."""
import argparse
import json
if __package__:
    from . import verify as v
else:
    import verify as v

b,k,check=v.b,v.k,v.check
HERE=v.HERE


def pilot(data):
    c=v.t.a.Cohort(38)
    for p,r in data.values():
        if p['founders']==38 and r['state']=='completed':
            c.add(p,r)
    ref=dict(zip(b.CODES,b.CONDITIONS,strict=True))
    copy,blank=ref['C'],ref['B']
    check(c.alive[copy]==3 and c.alive[blank]==c.intersection(copy,blank)==1,
          'pilot anchor inclusion')
    for key in ('XC','WC','RC'):
        t=ref[key]
        check(c.alive[t]==c.intersection(copy,t)==3,'unequal copy sets')
    for key in ('XB','XF'):
        t=ref[key]
        check(c.alive[t]==c.intersection(blank,t)==1,'unequal blank sets')
    check(all(c.alive[ref[s]]==0 for s in ('F','WF','RF')),'unexpected fresh survival')
    histogram={0:35,210:2,251:1}
    totals=[sum(row[i]*n for i,n in histogram.items()) for row in b.ROWS]
    for (a,d),value in zip(b.PAIRS,totals[11:],strict=True):
        c.put(c.shared,frozenset((ref[a],ref[d])),value)
    check(list(b.observed(c))==totals,'pilot histogram')
    fixed={}
    for name,obj in b.OBJECTIVES.items():
        value=sum(obj[i]*n for i,n in histogram.items())
        fixed[name]=dict(bounds=[value]*2,attained=[value]*2,sharp=True)
    return c,fixed


def evaluate(data,record=False):
    v.t.a.analyze(data)
    v.t.interruption(data)
    c,constants=pilot(data)
    stages={n:v.collect(data,n)[0] for n in (792,2048,8192)}
    large=stages[8192]
    suffix=large.net(c)
    sub=stages[792].net(c)
    first=v.proof(sub,'38_792',record)
    primary=v.proof(stages[792],'0_792',False)
    early=v.combine([constants,first],primary)
    rest=[v.proof(stages[y].net(stages[x]),str(x)+'_'+str(y),False)
          for x,y in v.CUTS[792][1:]]
    full=b.saved(b.observed(large))
    original=v.combine([primary,*rest],full)
    combined=v.combine([early,*rest],original)
    after={}
    for name,x in combined.items():
        offset=constants[name]['bounds'][0]
        after[name]={key:[n-offset for n in x[key]] for key in ('bounds','attained')}
        after[name]['sharp']=x['sharp']
    results={}
    for code,cohort,ranges in [('pilot',c,constants),('next754',sub,first),
                               ('after38',suffix,after),('all',large,combined)]:
        row=k.compare(cohort,ranges)
        results[code]={key:row[key] for key in
            ('origins','counts','copy_only','more_copy','majority_copy','all_sharp')}
    return dict(groups=results,additional={name:x['bounds'] for name,x in combined.items()
                if x['bounds']!=original[name]['bounds']})


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--record',action='store_true')
    args=cli.parse_args()
    output=evaluate(v.v.verify(),args.record)
    path=HERE/'pilot.json'
    if args.record:
        with path.open('x') as out:
            out.write(json.dumps(output,indent=2,sort_keys=True)+'\n')
    check(output==v.v.read(path),'pilot results differ')
    print("Additional changes",output['additional'])
