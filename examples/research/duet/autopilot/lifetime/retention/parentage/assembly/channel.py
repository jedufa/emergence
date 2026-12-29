"""Five observed controller changes on one verified pair of input sequences."""
import argparse
from itertools import product
from pathlib import Path
import json
from . import origin as o

a,z,check,HERE=o.a,o.z,o.check,o.HERE
FEATURES=((0,'retained',51),(0,'directed',67),(1,'directed',2),(0,'joint',29),(1,'joint',17))


def swap(token,j,post,prior):
    check(j+1<len(token) and token[j+1]==post and post!=prior,'restoration site mismatch')
    return token[:j+1]+prior+token[j+2:]


def properties(pair):
    return o.measure(a.canonical(tuple(pair)))


def location(pair):
    l,r=z.readouts(pair)
    check(len(l)==len(r)==305,'truncated readings')
    first=[]
    for j in range(len(l[-1][0])):
        first.append(next((k for k,(u,v) in enumerate(zip(l,r,strict=True),1)
                           if u[0][j]!=v[0][j]),None))
    stored=[]
    motor=[]
    contribution=[0]*7
    for j,(x,y,row) in enumerate(zip(l[-1][0],r[-1][0],z.r.decode(pair),strict=True),1):
        if x!=y:
            stored.append(j)
        effects=[96*(z.r.sign(x)-z.r.sign(y))*w for w in row[2]]
        if any(effects):
            motor.append(j)
        contribution=[x+y for x,y in zip(contribution,effects,strict=True)]
    check(contribution==[x-y for x,y in zip(l[-1][1],r[-1][1],strict=True)],'score sum')
    return dict(first_at_choice=first,stored=stored,motor=motor,score_difference=contribution)


def effect(pair,j):
    rows=z.r.decode(pair)
    if j in (51,67):
        return dict(rows[3 if j==51 else 4][1]).get(3,0)
    row,action={2:(0,0),17:(1,5),29:(2,5)}[j]
    return rows[row][2][action]


def trace(forms,path,start,change,partner):
    j,post,prior=change
    def revert(s):
        return swap(s,j,post,prior)
    observations=[]
    for k in range(start,len(path)):
        if k==start or path[k-1][2]!=path[k][2]:
            observations.append((k,properties((revert(path[k][2]),partner))['retained']))
    check(not observations[0][1] and observations[-1][1],'unverified retention contrast')
    gains=[k for (_,x),(k,y) in zip(observations,observations[1:]) if y and not x]
    report=[]
    for k in gains:
        old,new=(revert(path[i][2]) for i in [k-1,k])
        x=o.substitutions(old,new,revert(path[-1][2]),partner)
        report.append(dict(step=k,tick=forms[path[k][0]].tick,
                           before=location((old,partner)),after=location((new,partner)),**x))
    return dict(gains=report,losses=len(gains)-1,versions=len(observations))


def scan(forms,source):
    pair=forms[a.UID].pair
    paths=[a.chain(forms,2*a.UID+i) for i in (0,1)]
    sites={}
    details=[]
    for side,prop,j in FEATURES:
        gain=source['paths'][side][prop]
        k=gain['start']
        path=paths[side]
        old=path[k-1][2]
        new=path[k][2]
        check(a.difference(old,new)['positions']==[j] and old!=new and len(new)==len(old),
              'compound or wrong transition')
        check(all(j+1<len(s) and s[j+1]==new[j+1] for u,i,s in path[k:]),'site discontinuity')
        sites[j]=(j,new[j+1],old[j+1])
        temp=list(pair)
        temp[side]=swap(pair[side],*sites[j])
        before,after=effect(tuple(temp),j),effect(pair,j)
        check(before!=after,'unchanged expression')
        details.append(dict(position=j,step=k,tick=gain['tick'],before=before,after=after))
    check(len(sites)==5,'repeated address')
    patterns={k:[] for k in o.PROPERTIES}
    locations={}
    for mask in product((False,True),repeat=5):
        tokens=list(pair)
        included=[]
        for flag,(side,prop,j) in zip(mask,FEATURES,strict=True):
            if flag:
                tokens[side]=swap(tokens[side],*sites[j])
                included.append(j)
        for key,val in properties(tokens).items():
            if val:
                patterns[key].append(included)
        if not any(mask[2:]):
            locations['_'.join(map(str,included)) or 'original']=location(tuple(tokens))
    stage=trace(forms,paths[0],source['paths'][0]['retained']['start'],sites[51],pair[1])
    return dict(positions=details,restored=patterns,locations=locations,additional_retention=stage,
                plan_sha256=o.sha256((HERE/'CHANNEL.md').read_bytes()).hexdigest())


def report(work):
    data,forms=a.report(work)
    o.measure.cache_clear()
    check(a.aggregate(data)==json.loads((HERE/'summary.json').read_bytes()),'source drift')
    source=json.loads((HERE/'origin.json').read_bytes())
    for i in (0,1):
        recalculated=o.path_report(forms,a.chain(forms,2*a.UID+i),forms[a.UID].pair[1-i])
        check(recalculated==source['paths'][i],'different onset')
    return scan(forms,source)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work',type=Path,required=True)
    observed=report(cli.parse_args().work)
    check(observed==json.loads((HERE/'channel.json').read_bytes()),'channel drift')
    print("Verified five substitutions and all 32 settings.")
